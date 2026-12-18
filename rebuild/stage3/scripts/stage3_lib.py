import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LAB_FULL_PATH = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
FEAT_FULL_PATH = os.path.join(BASE, "rebuild", "features_dataset_full.parquet")
FLARE_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")

THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)


def get_55_features() -> list[str]:
    feats = list(joblib.load(BUNDLE_PATH)["features"])
    assert len(feats) == 55
    return feats


def load_usable_dataset() -> tuple[pd.DataFrame, list[str], pd.Series]:
    feats = get_55_features()
    feat_all = pd.read_parquet(FEAT_FULL_PATH)
    usable = feat_all[feat_all["excluded_label_window"] == False].copy().reset_index(drop=True)

    assert len(usable) == 713269, f"Expected 713269 usable rows, got {len(usable)}"
    assert int(usable["flare"].sum()) == 18984, f"Expected 18984 positives, got {usable['flare'].sum()}"
    assert int(usable["HARPNUM"].nunique()) == 1203
    assert int(usable.loc[usable["flare"] == 1, "HARPNUM"].nunique()) == 71
    assert np.isfinite(usable[feats].values).all()

    forbidden = {"prior_mx_flares", "flare", "classification", "HARPNUM", "NOAA_AR", "NOAA_ARS",
                 "T_REC", "T_REC_TAI", "T_REC_TAI_dt", "excluded_label_window"}
    assert len(set(feats) & forbidden) == 0

    lab_dates = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "T_REC"])
    harp_first_utc = lab_dates.groupby("HARPNUM")["T_REC"].min()
    usable["harp_first_utc"] = usable["HARPNUM"].map(harp_first_utc)
    return usable, feats, harp_first_utc


def get_protocol_b_split(usable: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cutoff_2015 = pd.Timestamp("2015-01-01 00:00:00")
    train_end_cutoff = pd.Timestamp("2014-12-30 00:00:00")

    test_mask = (usable["harp_first_utc"] >= cutoff_2015).values
    train_mask = ((usable["harp_first_utc"] < cutoff_2015) & (usable["T_REC"] < train_end_cutoff)).values
    drop_mask = ~(test_mask | train_mask)

    tr_idx = np.where(train_mask)[0]
    te_idx = np.where(test_mask)[0]
    dr_idx = np.where(drop_mask)[0]

    assert len(set(usable.iloc[tr_idx]["HARPNUM"].unique()) & set(usable.iloc[te_idx]["HARPNUM"].unique())) == 0
    assert usable.iloc[tr_idx]["T_REC"].max() < usable.iloc[te_idx]["T_REC"].min()
    return tr_idx, te_idx, dr_idx


def get_protocol_a_splits(usable: pd.DataFrame, repeats=(0, 1, 2)):
    X_dummy = np.zeros((len(usable), 1), dtype=np.int8)
    y = usable["flare"].values
    groups = usable["HARPNUM"].values
    splits = []
    for r in repeats:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        for f_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X_dummy, y, groups)):
            assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
            splits.append((r, f_idx, tr_idx, te_idx))
    return splits


def compute_tss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tss = recall - fpr
    return float(tss), float(recall), float(fpr), float(precision)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    tss, recall, fpr, precision = compute_tss(y_true, y_pred)
    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else None
    ap = float(average_precision_score(y_true, y_score)) if (y_true.sum() > 0) else None
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))
    return {
        "tss": tss,
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
        "roc_auc": roc_auc,
        "average_precision": ap,
        "brier": brier,
        "prevalence": float(y_true.mean()),
        "n_rows": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_harps": int(len(np.unique(groups))),
        "n_flaring_harps": int(len(np.unique(groups[y_true == 1]))),
    }


def select_oof_threshold(X_T: np.ndarray, y_T: np.ndarray, g_T: np.ndarray, fit_predict_fn, grid=THRESHOLD_GRID) -> tuple[float, float]:
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    oof_scores = np.zeros(len(y_T), dtype=np.float64)
    for tr_in, val_in in sgkf.split(X_T, y_T, g_T):
        if len(np.unique(y_T[tr_in])) < 2:
            oof_scores[val_in] = float(y_T[tr_in].mean())
        else:
            oof_scores[val_in] = fit_predict_fn(X_T[tr_in], y_T[tr_in], X_T[val_in])

    best_thr = float(grid[0])
    best_tss = -2.0
    for thr in grid:
        tss, _, _, _ = compute_tss(y_T, (oof_scores >= thr).astype(np.int8))
        if tss > best_tss:
            best_tss = tss
            best_thr = float(thr)
    return float(round(best_thr, 4)), float(best_tss)


def fit_eval_logistic_baseline(X_tr_2: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te_2: np.ndarray):
    def _fp(x_tr, y_in, x_val):
        sc = StandardScaler()
        x_tr_s = sc.fit_transform(x_tr)
        x_val_s = sc.transform(x_val)
        clf = LogisticRegression(class_weight="balanced", random_state=0, max_iter=1000)
        clf.fit(x_tr_s, y_in)
        return clf.predict_proba(x_val_s)[:, 1]

    thr, oof_tss = select_oof_threshold(X_tr_2, y_tr, g_tr, _fp)
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(X_tr_2)
    x_te_s = sc.transform(X_te_2)
    clf = LogisticRegression(class_weight="balanced", random_state=0, max_iter=1000)
    clf.fit(x_tr_s, y_tr)
    te_score = clf.predict_proba(x_te_s)[:, 1]
    te_pred = (te_score >= thr).astype(np.int8)
    return thr, oof_tss, te_score, te_pred


def bootstrap_protocol_b(y_test: np.ndarray, g_test: np.ndarray, preds_dict: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0) -> dict:
    uniq_harps = np.unique(g_test)
    n_h = len(uniq_harps)
    harp_to_idx = {int(h): i for i, h in enumerate(uniq_harps)}
    row_h_idx = np.array([harp_to_idx[int(h)] for h in g_test], dtype=np.int64)

    pos_per_h = np.bincount(row_h_idx, weights=(y_test == 1).astype(np.int64), minlength=n_h)
    neg_per_h = np.bincount(row_h_idx, weights=(y_test == 0).astype(np.int64), minlength=n_h)

    model_names = list(preds_dict.keys())
    tp_per_h = {}
    fp_per_h = {}
    for m, y_pred in preds_dict.items():
        tp_per_h[m] = np.bincount(row_h_idx, weights=((y_test == 1) & (y_pred == 1)).astype(np.int64), minlength=n_h)
        fp_per_h[m] = np.bincount(row_h_idx, weights=((y_test == 0) & (y_pred == 1)).astype(np.int64), minlength=n_h)

    rng = np.random.default_rng(seed)
    tss_samples = {m: [] for m in model_names}
    skipped = 0
    for _ in range(n_boot):
        draw = rng.integers(0, n_h, size=n_h)
        p_tot = float(pos_per_h[draw].sum())
        n_tot = float(neg_per_h[draw].sum())
        if p_tot == 0.0 or n_tot == 0.0:
            skipped += 1
            continue
        for m in model_names:
            tp_tot = float(tp_per_h[m][draw].sum())
            fp_tot = float(fp_per_h[m][draw].sum())
            tss_samples[m].append((tp_tot / p_tot) - (fp_tot / n_tot))

    intervals = {}
    for m in model_names:
        arr = np.asarray(tss_samples[m], dtype=np.float64)
        intervals[m] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }

    pairs = [
        ("xgboost_minus_persistence", "xgboost", "persistence"),
        ("brf_minus_persistence", "brf", "persistence"),
        ("xgboost_minus_brf", "xgboost", "brf"),
        ("xgb_plus_prior_minus_xgboost", "xgb_plus_prior", "xgboost"),
        ("xgb_no_lat_minus_xgboost", "xgb_no_lat", "xgboost"),
    ]
    paired_diffs = {}
    for pname, m_a, m_b in pairs:
        if m_a in tss_samples and m_b in tss_samples:
            diff_arr = np.asarray(tss_samples[m_a]) - np.asarray(tss_samples[m_b])
            lo, hi = float(np.percentile(diff_arr, 2.5)), float(np.percentile(diff_arr, 97.5))
            paired_diffs[pname] = {
                "mean": float(diff_arr.mean()),
                "ci95": [lo, hi],
                "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            }

    return {
        "n_boot": n_boot,
        "n_valid": n_boot - skipped,
        "n_skipped": skipped,
        "seed": seed,
        "tss_intervals": intervals,
        "paired_differences": paired_diffs,
    }


def build_union_harp_map(df_src: pd.DataFrame) -> pd.DataFrame:
    hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm_exp = hm.assign(AR=hm["NOAA_ARS"].fillna("").str.split(",")).explode("AR")
    hm_exp["AR"] = pd.to_numeric(hm_exp["AR"], errors="coerce")
    hm_exp = hm_exp.dropna(subset=["AR"])
    hm_exp["AR"] = hm_exp["AR"].astype("int64")
    hm_exp = hm_exp[hm_exp["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates()

    na_df = df_src.loc[df_src["NOAA_AR"] > 0, ["HARPNUM", "NOAA_AR"]].drop_duplicates().rename(columns={"NOAA_AR": "AR"})
    s_ars = df_src[["HARPNUM", "NOAA_ARS"]].drop_duplicates().copy()
    s_ars = s_ars[~s_ars["NOAA_ARS"].astype(str).str.strip().isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])]
    s_ars = s_ars.assign(AR=s_ars["NOAA_ARS"].astype(str).str.split(",")).explode("AR")
    s_ars["AR"] = pd.to_numeric(s_ars["AR"], errors="coerce")
    s_ars = s_ars.dropna(subset=["AR"])
    s_ars["AR"] = s_ars["AR"].astype("int64")
    s_ars = s_ars[s_ars["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates()
    return pd.concat([hm_exp, na_df, s_ars], ignore_index=True).drop_duplicates().reset_index(drop=True)


def compute_protocol_b_diagnostics(te_df: pd.DataFrame, preds_dict: dict[str, np.ndarray], full_df_for_map: pd.DataFrame) -> dict:
    y_te = te_df["flare"].values
    g_te = te_df["HARPNUM"].values

    # 1. Per-HARP table for flaring test HARPs
    flaring_harps = sorted(np.unique(g_te[y_te == 1]).tolist())
    per_harp = {}
    for m, y_pred in preds_dict.items():
        rows_h = []
        for h in flaring_harps:
            hm = g_te == h
            pos = int((y_te[hm] == 1).sum())
            tp = int(((y_te[hm] == 1) & (y_pred[hm] == 1)).sum())
            rec = tp / pos
            assert tp <= pos and rec <= 1.0
            rows_h.append({"HARPNUM": int(h), "positives": pos, "tp": tp, "recall": float(rec)})
        per_harp[m] = rows_h

    # 2. Lead-time bins: time from T_REC to NEXT M/X flare of any AR in the HARP's union AR set
    union_map = build_union_harp_map(full_df_for_map)
    flares = pd.read_parquet(FLARE_PATH)
    flares["cls"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl_mx = flares[flares["cls"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].copy()
    fl_mx_harp = fl_mx.merge(union_map, left_on="ar_noaanum", right_on="AR", how="inner")
    harp_flare_times = {
        int(h): np.sort(grp["event_starttime"].values.astype("datetime64[ns]"))
        for h, grp in fl_mx_harp.groupby("HARPNUM")
    }

    pos_idx = np.where(y_te == 1)[0]
    lead_hours = np.full(len(pos_idx), np.nan, dtype=np.float64)
    t_rec_arr = te_df["T_REC"].values.astype("datetime64[ns]")
    for i, r_idx in enumerate(pos_idx):
        h = int(g_te[r_idx])
        t_val = t_rec_arr[r_idx]
        ev_times = harp_flare_times[h]
        # Strict > T_REC -> side='right' finds first event strictly after t_val
        j = int(np.searchsorted(ev_times, t_val, side="right"))
        assert j < len(ev_times)
        dt_h = (ev_times[j] - t_val) / np.timedelta64(1, "h")
        assert 0.0 < dt_h <= 24.0, f"Unexpected lead time {dt_h}h for HARP {h}"
        lead_hours[i] = float(dt_h)

    bins = [(0.0, 6.0, "0-6h"), (6.0, 12.0, "6-12h"), (12.0, 18.0, "12-18h"), (18.0, 24.0, "18-24h")]
    prior_pos = te_df["prior_mx_flares"].values[pos_idx]

    def _bin_table(subset_mask: np.ndarray) -> dict:
        out = {}
        for m, y_pred in preds_dict.items():
            yp_pos = y_pred[pos_idx]
            m_bins = []
            tot_checked = 0
            for lo, hi, lbl in bins:
                bm = subset_mask & (lead_hours > lo) & (lead_hours <= hi)
                tot_checked += int(bm.sum())
                n_p = int(bm.sum())
                n_h = int(len(np.unique(g_te[pos_idx[bm]]))) if n_p > 0 else 0
                rec = float((yp_pos[bm] == 1).sum() / n_p) if n_p > 0 else None
                m_bins.append({"bin": lbl, "positives": n_p, "distinct_harps": n_h, "recall": rec})
            assert tot_checked == int(subset_mask.sum())
            out[m] = m_bins
        return out

    return {
        "per_harp": per_harp,
        "lead_time_all_positives": _bin_table(np.ones(len(pos_idx), dtype=bool)),
        "lead_time_first_flare_only": _bin_table(prior_pos == 0),
    }
