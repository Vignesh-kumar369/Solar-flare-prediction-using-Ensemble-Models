import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage3\scripts")
from stage3_lib import (
    BASE,
    FEAT_FULL_PATH,
    LAB_FULL_PATH,
    HARP_MAP_PATH,
    compute_tss,
    get_protocol_b_split,
)

STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")
STAGE5_DIR = os.path.join(BASE, "rebuild", "stage5")
TASKS_DIR = os.path.join(STAGE3_DIR, "tasks")


def ci95(arr: np.ndarray) -> list[float]:
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def split_summary(df_part: pd.DataFrame) -> dict:
    out = {}
    for flag, lbl in [(True, "with_ar"), (False, "without_ar")]:
        sub = df_part[df_part["has_ar"] == flag]
        n_pos = int((sub["flare"] == 1).sum())
        n_neg = int((sub["flare"] == 0).sum())
        out[lbl] = {
            "harps": int(sub["HARPNUM"].nunique()),
            "flaring_harps": int(sub.loc[sub["flare"] == 1, "HARPNUM"].nunique()),
            "nonflaring_harps": int(sub["HARPNUM"].nunique() - sub.loc[sub["flare"] == 1, "HARPNUM"].nunique()),
            "rows": int(len(sub)),
            "positive_rows": n_pos,
            "negative_rows": n_neg,
        }
    return out


def main():
    os.makedirs(STAGE5_DIR, exist_ok=True)
    with open(os.path.join(STAGE3_DIR, "results.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)

    models = list(s3["protocol_b"]["metrics"].keys())

    # Exact has_ar definition:
    # NOAA_AR > 0 on any row in labeled_dataset_full.parquet OR >=1 AR in all_harps_with_noaa_ars_2026-12-15.txt
    hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm_exp = hm.assign(AR=hm["NOAA_ARS"].fillna("").str.split(",")).explode("AR")
    hm_exp["AR"] = pd.to_numeric(hm_exp["AR"], errors="coerce")
    jsoc_harps = set(hm_exp.loc[hm_exp["AR"] > 0, "HARPNUM"].unique().tolist())

    lab = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "T_REC", "NOAA_AR"])
    noaa_harps = set(lab.loc[lab["NOAA_AR"] > 0, "HARPNUM"].unique().tolist())
    has_ar_set = jsoc_harps | noaa_harps

    feat = pd.read_parquet(
        FEAT_FULL_PATH,
        columns=["HARPNUM", "T_REC", "flare", "excluded_label_window"],
    )
    usable = feat[feat["excluded_label_window"] == False].copy().reset_index(drop=True)
    usable["harp_first_utc"] = usable["HARPNUM"].map(lab.groupby("HARPNUM")["T_REC"].min())
    usable["has_ar"] = usable["HARPNUM"].isin(has_ar_set)

    trB, teB, _ = get_protocol_b_split(usable)
    tr_df = usable.iloc[trB][["HARPNUM", "T_REC", "flare", "has_ar"]].copy().reset_index(drop=True)
    te_df = usable.iloc[teB][["HARPNUM", "T_REC", "flare", "has_ar"]].copy().reset_index(drop=True)

    y_te = te_df["flare"].values.astype(np.int8)
    g_te = te_df["HARPNUM"].values.astype(np.int64)
    has_ar_row = te_df["has_ar"].values

    assert len(te_df) == 343573 and int(y_te.sum()) == 7280

    # Load saved predictions & assert exact TSS reproduction
    preds = {}
    scores = {}
    thresholds = {}
    for m in models:
        npz = np.load(os.path.join(TASKS_DIR, f"B_r0_f0_{m}.npz"))
        yp = npz["y_pred"].astype(np.int8)
        ys = npz["y_score"].astype(np.float64)
        tss, _, _, _ = compute_tss(y_te, yp)
        assert abs(tss - s3["protocol_b"]["metrics"][m]["tss"]) < 1e-9, f"Mismatch {m}"
        preds[m] = yp
        scores[m] = ys
        thresholds[m] = s3["protocol_b"]["metrics"][m]["threshold"]
    print("Verified saved Protocol B predictions reproduce results.json TSS (<1e-9).")

    # 1. Train & Test AR breakdown
    train_breakdown = split_summary(tr_df)
    test_breakdown = split_summary(te_df)

    # 2. Test negative FPR split (without AR vs with AR)
    neg_no_ar = (y_te == 0) & (~has_ar_row)
    neg_with_ar = (y_te == 0) & has_ar_row
    fpr_by_ar_status = {}
    for m in models:
        yp = preds[m]
        fp_no = int(((yp == 1) & neg_no_ar).sum())
        fp_yes = int(((yp == 1) & neg_with_ar).sum())
        n_no = int(neg_no_ar.sum())
        n_yes = int(neg_with_ar.sum())
        fpr_by_ar_status[m] = {
            "without_ar_neg_rows": n_no,
            "without_ar_fp": fp_no,
            "without_ar_fpr": float(fp_no / n_no),
            "with_ar_neg_rows": n_yes,
            "with_ar_fp": fp_yes,
            "with_ar_fpr": float(fp_yes / n_yes),
        }

    # 3. Re-evaluation on has_ar==True test rows + 2,000 HARP-bootstrap on has_ar HARPs (seed 0)
    ar_mask = has_ar_row
    y_ar = y_te[ar_mask]
    g_ar = g_te[ar_mask]
    uniq_ar_harps = np.unique(g_ar)
    n_h_ar = len(uniq_ar_harps)
    ar_harp_to_idx = {int(h): i for i, h in enumerate(uniq_ar_harps)}
    row_ar_idx = np.array([ar_harp_to_idx[int(h)] for h in g_ar], dtype=np.int64)

    pos_h_ar = np.bincount(row_ar_idx, weights=(y_ar == 1).astype(np.int64), minlength=n_h_ar)
    neg_h_ar = np.bincount(row_ar_idx, weights=(y_ar == 0).astype(np.int64), minlength=n_h_ar)
    is_fl_ar = pos_h_ar > 0
    assert int(is_fl_ar.sum()) == 29 and int((~is_fl_ar).sum()) == 160

    n_boot = 2000
    rng_ar = np.random.default_rng(0)
    draws_ar = rng_ar.integers(0, n_h_ar, size=(n_boot, n_h_ar))

    # Full-set coupled bootstrap draws (seed 0 over all 609 HARPs) to compare AR-only vs Full consistently
    uniq_full_harps = np.unique(g_te)
    n_h_full = len(uniq_full_harps)
    full_harp_to_idx = {int(h): i for i, h in enumerate(uniq_full_harps)}
    row_full_idx = np.array([full_harp_to_idx[int(h)] for h in g_te], dtype=np.int64)
    full_harp_has_ar = np.array([int(h) in ar_harp_to_idx for h in uniq_full_harps], dtype=bool)
    pos_h_full = np.bincount(row_full_idx, weights=(y_te == 1).astype(np.int64), minlength=n_h_full)
    neg_h_full = np.bincount(row_full_idx, weights=(y_te == 0).astype(np.int64), minlength=n_h_full)
    rng_full = np.random.default_rng(0)
    draws_full = rng_full.integers(0, n_h_full, size=(n_boot, n_h_full))

    tp_h_ar, fp_h_ar = {}, {}
    tp_h_full, fp_h_full = {}, {}
    for m in models:
        yp_ar = preds[m][ar_mask]
        tp_h_ar[m] = np.bincount(row_ar_idx, weights=((y_ar == 1) & (yp_ar == 1)).astype(np.int64), minlength=n_h_ar)
        fp_h_ar[m] = np.bincount(row_ar_idx, weights=((y_ar == 0) & (yp_ar == 1)).astype(np.int64), minlength=n_h_ar)

        yp_f = preds[m]
        tp_h_full[m] = np.bincount(row_full_idx, weights=((y_te == 1) & (yp_f == 1)).astype(np.int64), minlength=n_h_full)
        fp_h_full[m] = np.bincount(row_full_idx, weights=((y_te == 0) & (yp_f == 1)).astype(np.int64), minlength=n_h_full)

    boot_ar_metrics = {m: {"tss": [], "recall": [], "fpr": [], "precision": []} for m in models}
    skipped_ar = 0
    for b in range(n_boot):
        d = draws_ar[b]
        p_t = float(pos_h_ar[d].sum())
        n_t = float(neg_h_ar[d].sum())
        if p_t == 0.0 or n_t == 0.0:
            skipped_ar += 1
            continue
        for m in models:
            tp_t = float(tp_h_ar[m][d].sum())
            fp_t = float(fp_h_ar[m][d].sum())
            r_v = tp_t / p_t
            f_v = fp_t / n_t
            pr_v = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0.0 else 0.0
            boot_ar_metrics[m]["tss"].append(r_v - f_v)
            boot_ar_metrics[m]["recall"].append(r_v)
            boot_ar_metrics[m]["fpr"].append(f_v)
            boot_ar_metrics[m]["precision"].append(pr_v)

    # Coupled bootstrap (same 609-HARP draw, full vs AR-only subset of that draw)
    coupled_tss_full = {m: [] for m in models}
    coupled_tss_ar = {m: [] for m in models}
    skipped_coupled = 0
    for b in range(n_boot):
        df_b = draws_full[b]
        pf = float(pos_h_full[df_b].sum())
        nf = float(neg_h_full[df_b].sum())
        df_b_ar = df_b[full_harp_has_ar[df_b]]
        pa = float(pos_h_full[df_b_ar].sum()) if len(df_b_ar) > 0 else 0.0
        na = float(neg_h_full[df_b_ar].sum()) if len(df_b_ar) > 0 else 0.0
        if pf == 0.0 or nf == 0.0 or pa == 0.0 or na == 0.0:
            skipped_coupled += 1
            continue
        for m in models:
            coupled_tss_full[m].append(float(tp_h_full[m][df_b].sum() / pf - fp_h_full[m][df_b].sum() / nf))
            coupled_tss_ar[m].append(float(tp_h_full[m][df_b_ar].sum() / pa - fp_h_full[m][df_b_ar].sum() / na))

    ar_only_eval = {}
    for m in models:
        tss_pt, rec_pt, fpr_pt, prec_pt = compute_tss(y_ar, preds[m][ar_mask])
        tss_full_pt = s3["protocol_b"]["metrics"][m]["tss"]
        delta_arr = np.asarray(coupled_tss_ar[m]) - np.asarray(coupled_tss_full[m])
        ar_only_eval[m] = {
            "threshold": thresholds[m],
            "tss": float(tss_pt),
            "tss_ci95": ci95(np.asarray(boot_ar_metrics[m]["tss"])),
            "recall": float(rec_pt),
            "recall_ci95": ci95(np.asarray(boot_ar_metrics[m]["recall"])),
            "fpr": float(fpr_pt),
            "fpr_ci95": ci95(np.asarray(boot_ar_metrics[m]["fpr"])),
            "precision": float(prec_pt),
            "precision_ci95": ci95(np.asarray(boot_ar_metrics[m]["precision"])),
            "prevalence": float(y_ar.mean()),
            "n_rows": int(len(y_ar)),
            "n_pos": int(y_ar.sum()),
            "n_flaring_harps": int(is_fl_ar.sum()),
            "n_nonflaring_harps": int((~is_fl_ar).sum()),
            "n_skipped_boot": skipped_ar,
            "full_tss": float(tss_full_pt),
            "tss_ar_minus_full": float(tss_pt - tss_full_pt),
            "tss_ar_minus_full_ci95": ci95(delta_arr),
        }

    pair_defs = [
        ("xgboost_minus_persistence", "xgboost", "persistence"),
        ("brf_minus_persistence", "brf", "persistence"),
        ("xgboost_minus_brf", "xgboost", "brf"),
        ("xgboost_minus_logreg", "xgboost", "logreg_usflux_rvalue"),
    ]
    paired_ar = {}
    for pname, ma, mb in pair_defs:
        ar_pt = ar_only_eval[ma]["tss"] - ar_only_eval[mb]["tss"]
        ar_arr = np.asarray(boot_ar_metrics[ma]["tss"]) - np.asarray(boot_ar_metrics[mb]["tss"])
        full_pt = s3["protocol_b"]["metrics"][ma]["tss"] - s3["protocol_b"]["metrics"][mb]["tss"]
        coupled_diff_ar = np.asarray(coupled_tss_ar[ma]) - np.asarray(coupled_tss_ar[mb])
        coupled_diff_full = np.asarray(coupled_tss_full[ma]) - np.asarray(coupled_tss_full[mb])
        diff_of_diffs = coupled_diff_ar - coupled_diff_full
        ci_ar = ci95(ar_arr)
        ci_dod = ci95(diff_of_diffs)
        paired_ar[pname] = {
            "ar_only_diff": float(ar_pt),
            "ar_only_ci95": ci_ar,
            "ar_only_excludes_zero": bool((ci_ar[0] > 0.0) or (ci_ar[1] < 0.0)),
            "full_set_diff": float(full_pt),
            "ar_diff_minus_full_diff": float(ar_pt - full_pt),
            "ar_diff_minus_full_diff_ci95": ci_dod,
            "ar_diff_minus_full_diff_excludes_zero": bool((ci_dod[0] > 0.0) or (ci_dod[1] < 0.0)),
            "n_skipped_ar": skipped_ar,
            "n_skipped_coupled": skipped_coupled,
        }

    # 4. HARP-level max-score ROC AUC (AR-only) + Within-HARP AUC (AR-only)
    harp_max_auc_ar = {}
    for m in models:
        sc_ar = scores[m][ar_mask]
        max_sc_h = np.full(n_h_ar, -np.inf, dtype=np.float64)
        np.maximum.at(max_sc_h, row_ar_idx, sc_ar)
        harp_max_auc_ar[m] = {
            "roc_auc_ar_only": float(roc_auc_score(is_fl_ar.astype(np.int8), max_sc_h)),
            "is_hard_label_baseline": thresholds[m] is None,
        }

    within_models = ["xgboost", "brf", "logreg_usflux_rvalue", "xgb_no_lat"]
    ar_fl_harps = sorted(uniq_ar_harps[is_fl_ar].tolist())
    within_eligible = []
    for h in ar_fl_harps:
        idx_h = np.where((g_te == h) & ar_mask)[0]
        y_h = y_te[idx_h]
        n_p, n_n = int((y_h == 1).sum()), int((y_h == 0).sum())
        if n_p >= 20 and n_n >= 20:
            within_eligible.append((int(h), idx_h, y_h, n_p, n_n))

    rng_w = np.random.default_rng(0)
    draws_w = rng_w.integers(0, len(within_eligible), size=(n_boot, len(within_eligible)))
    within_harp_ar = {}
    for m in within_models:
        aucs = np.array([roc_auc_score(y_h, scores[m][idx_h]) for _, idx_h, y_h, _, _ in within_eligible], dtype=np.float64)
        b_means = np.array([aucs[draws_w[b]].mean() for b in range(n_boot)], dtype=np.float64)
        within_harp_ar[m] = {
            "n_eligible_harps": len(within_eligible),
            "mean": float(aucs.mean()),
            "ci95": ci95(b_means),
            "median": float(np.median(aucs)),
            "count_gt_0_7": int((aucs > 0.7).sum()),
            "share_gt_0_7": float((aucs > 0.7).mean()),
        }

    out = {
        "has_ar_definition": "NOAA_AR > 0 on any row in labeled_dataset_full.parquet OR >=1 AR in all_harps_with_noaa_ars_2026-12-15.txt",
        "splits_ar_breakdown": {"train": train_breakdown, "test": test_breakdown},
        "fpr_by_ar_status": fpr_by_ar_status,
        "ar_only_evaluation": ar_only_eval,
        "paired_tss_diffs_ar_only": paired_ar,
        "harp_level_max_score_roc_auc_ar_only": harp_max_auc_ar,
        "within_harp_auc_all_neg_ar_only": within_harp_ar,
    }
    out_json = os.path.join(STAGE5_DIR, "stage5_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("1. Train AR/noAR:", train_breakdown["with_ar"]["harps"], "AR /", train_breakdown["without_ar"]["harps"], "noAR | Test AR/noAR:", test_breakdown["with_ar"]["harps"], "AR /", test_breakdown["without_ar"]["harps"], "noAR")
    print("2. AR-only TSS (skipped=" + str(skipped_ar) + "): " + ", ".join(f"{m}={ar_only_eval[m]['tss']:.3f} (Δfull={ar_only_eval[m]['tss_ar_minus_full']:+.3f})" for m in models))
    print("3. Paired AR-only diffs: " + ", ".join(f"{k}={v['ar_only_diff']:+.3f} (Δfull={v['ar_diff_minus_full_diff']:+.3f})" for k, v in paired_ar.items()))
    print("4. Within-HARP eligible AR flaring HARPs:", len(within_eligible), "| HARP max AUC XGB/BRF:", round(harp_max_auc_ar["xgboost"]["roc_auc_ar_only"], 3), round(harp_max_auc_ar["brf"]["roc_auc_ar_only"], 3))
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
