import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage3\scripts")
from stage3_lib import (
    BASE,
    FLARE_PATH,
    HARP_MAP_PATH,
    bootstrap_protocol_b,
    build_union_harp_map,
    compute_tss,
)
from stage3b_lib import (
    FEAT_FULL_PATH,
    LAB_FULL_PATH,
    get_protocol_b_split,
    load_usable_dataset,
)

STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")
STAGE6_DIR = os.path.join(BASE, "rebuild", "stage6")
FIG_DIR = os.path.join(STAGE6_DIR, "figures")
TASKS_DIR = os.path.join(STAGE3_DIR, "tasks")

MODEL_COLORS = {
    "persistence": "#7f7f7f",
    "usflux_median": "#bcbd22",
    "usflux_tuned": "#17becf",
    "logreg_usflux_rvalue": "#2ca02c",
    "xgboost": "#1f77b4",
    "brf": "#ff7f0e",
    "xgb_plus_prior": "#d62728",
    "xgb_no_lat": "#9467bd",
}


def ci95(arr: np.ndarray) -> list[float]:
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def compute_has_ar_set() -> set[int]:
    hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm_exp = hm.assign(AR=hm["NOAA_ARS"].fillna("").str.split(",")).explode("AR")
    hm_exp["AR"] = pd.to_numeric(hm_exp["AR"], errors="coerce")
    jsoc_harps = set(hm_exp.loc[hm_exp["AR"] > 0, "HARPNUM"].unique().tolist())

    lab = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "NOAA_AR"])
    noaa_harps = set(lab.loc[lab["NOAA_AR"] > 0, "HARPNUM"].unique().tolist())
    return jsoc_harps | noaa_harps


def prebuild_rank_index(y: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores, kind="mergesort")
    s_s = scores[order]
    y_s = y[order]
    u_mask = np.r_[True, np.diff(s_s) != 0]
    grp = np.cumsum(u_mask) - 1
    K = int(grp[-1]) + 1
    pos_m = y_s == 1
    return {
        "order": order,
        "pos_m": pos_m,
        "grp_p": grp[pos_m],
        "grp_n": grp[~pos_m],
        "K": K,
    }


def fast_auc_ap_from_weights(rank_idx: dict, row_weights: np.ndarray) -> tuple[float, float]:
    w_ord = row_weights[rank_idx["order"]]
    pos_m = rank_idx["pos_m"]
    K = rank_idx["K"]
    tp_k = np.bincount(rank_idx["grp_p"], weights=w_ord[pos_m], minlength=K)
    fp_k = np.bincount(rank_idx["grp_n"], weights=w_ord[~pos_m], minlength=K)
    TP = np.cumsum(tp_k)
    FP = np.cumsum(fp_k)
    P = float(TP[-1])
    N = float(FP[-1])
    nz = tp_k > 0
    ap = float(np.sum((TP[nz] / (TP[nz] + FP[nz])) * (tp_k[nz] / P)))
    auc = float(np.sum((TP - 0.5 * tp_k) * fp_k) / (P * N))
    return auc, ap


def evaluate_population(
    pop_name: str,
    pop_df: pd.DataFrame,
    pop_mask: np.ndarray,
    preds: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float | None],
    models: list[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    y = pop_df["flare"].values.astype(np.int8)
    g = pop_df["HARPNUM"].values.astype(np.int64)
    usflux = pop_df["USFLUX"].values.astype(np.float64)

    uniq_harps = np.unique(g)
    n_h = len(uniq_harps)
    harp_to_idx = {int(h): i for i, h in enumerate(uniq_harps)}
    row_h_idx = np.array([harp_to_idx[int(h)] for h in g], dtype=np.int64)

    pos_per_h = np.bincount(row_h_idx, weights=(y == 1).astype(np.int64), minlength=n_h)
    neg_per_h = np.bincount(row_h_idx, weights=(y == 0).astype(np.int64), minlength=n_h)
    is_fl_h = pos_per_h > 0

    tp_per_h, fp_per_h = {}, {}
    preds_pop = {}
    for m in models:
        yp = preds[m][pop_mask]
        preds_pop[m] = yp
        tp_per_h[m] = np.bincount(row_h_idx, weights=((y == 1) & (yp == 1)).astype(np.int64), minlength=n_h)
        fp_per_h[m] = np.bincount(row_h_idx, weights=((y == 0) & (yp == 1)).astype(np.int64), minlength=n_h)

    # Cross-check against stage3_lib.bootstrap_protocol_b
    ref_boot = bootstrap_protocol_b(y, g, preds_pop, n_boot=n_boot, seed=seed)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_h, size=(n_boot, n_h))

    boot_metrics = {m: {"tss": [], "recall": [], "fpr": [], "precision": []} for m in models}
    valid_draws = []
    skipped = 0
    for b in range(n_boot):
        d = draws[b]
        p_tot = float(pos_per_h[d].sum())
        n_tot = float(neg_per_h[d].sum())
        if p_tot == 0.0 or n_tot == 0.0:
            skipped += 1
            continue
        valid_draws.append(d)
        for m in models:
            tp_t = float(tp_per_h[m][d].sum())
            fp_t = float(fp_per_h[m][d].sum())
            r_v = tp_t / p_tot
            f_v = fp_t / n_tot
            pr_v = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0.0 else 0.0
            boot_metrics[m]["tss"].append(r_v - f_v)
            boot_metrics[m]["recall"].append(r_v)
            boot_metrics[m]["fpr"].append(f_v)
            boot_metrics[m]["precision"].append(pr_v)

    assert skipped == ref_boot["n_skipped"]

    # Point metrics + bootstrap percentile CIs (point estimate, never boot_mean)
    metrics_out = {}
    for m in models:
        tss_pt, rec_pt, fpr_pt, prec_pt = compute_tss(y, preds_pop[m])
        ci_tss = ci95(np.asarray(boot_metrics[m]["tss"], dtype=np.float64))
        assert np.allclose(ci_tss, ref_boot["tss_intervals"][m]["ci95"], atol=1e-12)
        metrics_out[m] = {
            "threshold": thresholds[m],
            "tss": float(tss_pt),
            "tss_ci95": ci_tss,
            "recall": float(rec_pt),
            "recall_ci95": ci95(np.asarray(boot_metrics[m]["recall"], dtype=np.float64)),
            "fpr": float(fpr_pt),
            "fpr_ci95": ci95(np.asarray(boot_metrics[m]["fpr"], dtype=np.float64)),
            "precision": float(prec_pt),
            "precision_ci95": ci95(np.asarray(boot_metrics[m]["precision"], dtype=np.float64)),
        }

    # Paired TSS differences (point diff + bootstrap percentile CI)
    pair_specs = [
        ("xgboost_minus_persistence", "xgboost", "persistence"),
        ("brf_minus_persistence", "brf", "persistence"),
        ("xgboost_minus_brf", "xgboost", "brf"),
        ("xgboost_minus_usflux_tuned", "xgboost", "usflux_tuned"),
        ("brf_minus_usflux_tuned", "brf", "usflux_tuned"),
        ("usflux_tuned_minus_persistence", "usflux_tuned", "persistence"),
        ("xgb_plus_prior_minus_xgboost", "xgb_plus_prior", "xgboost"),
        ("xgb_no_lat_minus_xgboost", "xgb_no_lat", "xgboost"),
    ]
    paired_tss_diffs = {}
    for pname, ma, mb in pair_specs:
        pt_diff = float(metrics_out[ma]["tss"] - metrics_out[mb]["tss"])
        diff_arr = np.asarray(boot_metrics[ma]["tss"]) - np.asarray(boot_metrics[mb]["tss"])
        ci = ci95(diff_arr)
        paired_tss_diffs[pname] = {
            "point_diff": pt_diff,
            "ci95": ci,
            "excludes_zero": bool((ci[0] > 0.0) or (ci[1] < 0.0)),
        }

    # Paired HARP-bootstrap AP and ROC AUC (xgboost minus brf)
    sc_xgb = scores["xgboost"][pop_mask]
    sc_brf = scores["brf"][pop_mask]
    pt_auc_xgb = float(roc_auc_score(y, sc_xgb))
    pt_auc_brf = float(roc_auc_score(y, sc_brf))
    pt_ap_xgb = float(average_precision_score(y, sc_xgb))
    pt_ap_brf = float(average_precision_score(y, sc_brf))

    rk_xgb = prebuild_rank_index(y, sc_xgb)
    rk_brf = prebuild_rank_index(y, sc_brf)
    ones_w = np.ones(len(y), dtype=np.float64)
    chk_auc_x, chk_ap_x = fast_auc_ap_from_weights(rk_xgb, ones_w)
    chk_auc_b, chk_ap_b = fast_auc_ap_from_weights(rk_brf, ones_w)
    assert abs(chk_auc_x - pt_auc_xgb) < 1e-12 and abs(chk_ap_x - pt_ap_xgb) < 1e-12
    assert abs(chk_auc_b - pt_auc_brf) < 1e-12 and abs(chk_ap_b - pt_ap_brf) < 1e-12

    boot_auc_xgb, boot_auc_brf = [], []
    boot_ap_xgb, boot_ap_brf = [], []
    for d in valid_draws:
        h_w = np.bincount(d, minlength=n_h).astype(np.float64)
        rw = h_w[row_h_idx]
        ax, apx = fast_auc_ap_from_weights(rk_xgb, rw)
        ab, apb = fast_auc_ap_from_weights(rk_brf, rw)
        boot_auc_xgb.append(ax)
        boot_auc_brf.append(ab)
        boot_ap_xgb.append(apx)
        boot_ap_brf.append(apb)

    auc_diff_arr = np.asarray(boot_auc_xgb) - np.asarray(boot_auc_brf)
    ap_diff_arr = np.asarray(boot_ap_xgb) - np.asarray(boot_ap_brf)
    ci_auc_diff = ci95(auc_diff_arr)
    ci_ap_diff = ci95(ap_diff_arr)
    paired_rank_metrics = {
        "roc_auc": {
            "xgboost": pt_auc_xgb,
            "xgboost_ci95": ci95(np.asarray(boot_auc_xgb)),
            "brf": pt_auc_brf,
            "brf_ci95": ci95(np.asarray(boot_auc_brf)),
            "xgboost_minus_brf": float(pt_auc_xgb - pt_auc_brf),
            "xgboost_minus_brf_ci95": ci_auc_diff,
            "excludes_zero": bool((ci_auc_diff[0] > 0.0) or (ci_auc_diff[1] < 0.0)),
        },
        "average_precision": {
            "xgboost": pt_ap_xgb,
            "xgboost_ci95": ci95(np.asarray(boot_ap_xgb)),
            "brf": pt_ap_brf,
            "brf_ci95": ci95(np.asarray(boot_ap_brf)),
            "xgboost_minus_brf": float(pt_ap_xgb - pt_ap_brf),
            "xgboost_minus_brf_ci95": ci_ap_diff,
            "excludes_zero": bool((ci_ap_diff[0] > 0.0) or (ci_ap_diff[1] < 0.0)),
        },
    }

    # Region-level descriptive AUC at each test HARP's first usable row (no max-over-lifetime score)
    # Find index of minimum T_REC per HARP within pop_df
    first_row_pos = pop_df.groupby("HARPNUM")["T_REC"].idxmin().loc[uniq_harps].values
    y_h_region = is_fl_h.astype(np.int8)
    first_scores = {
        "xgboost": sc_xgb[first_row_pos],
        "brf": sc_brf[first_row_pos],
        "USFLUX": usflux[first_row_pos],
    }

    rng_r = np.random.default_rng(seed)
    draws_r = rng_r.integers(0, n_h, size=(n_boot, n_h))
    valid_draws_r = [d for d in draws_r if 0 < int(y_h_region[d].sum()) < n_h]
    skipped_r = n_boot - len(valid_draws_r)

    region_first_row_auc = {"n_harps": int(n_h), "n_flaring_harps": int(y_h_region.sum()), "n_boot_skipped": skipped_r, "predictors": {}}
    for p_name, sc_v in first_scores.items():
        pt_auc_r = float(roc_auc_score(y_h_region, sc_v))
        b_aucs_r = [float(roc_auc_score(y_h_region[d], sc_v[d])) for d in valid_draws_r]
        region_first_row_auc["predictors"][p_name] = {
            "auc": pt_auc_r,
            "ci95": ci95(np.asarray(b_aucs_r, dtype=np.float64)),
        }

    # Restricted first-flare within-HARP AUC:
    # positives: prior_mx_flares == 0 & flare == 1; negatives: T_REC < first_pos_time - 24h
    fl_harps_list = sorted(uniq_harps[is_fl_h].tolist())
    elig_harps = []
    for h in fl_harps_list:
        h_mask = g == h
        sub = pop_df.loc[h_mask]
        first_pos_t = sub.loc[sub["flare"] == 1, "T_REC"].min()
        pos_m = (sub["prior_mx_flares"].values == 0) & (sub["flare"].values == 1)
        neg_m = sub["T_REC"].values < np.datetime64(first_pos_t - pd.Timedelta(hours=24))
        n_p, n_n = int(pos_m.sum()), int(neg_m.sum())
        if n_p >= 20 and n_n >= 20:
            sub_idx = sub.index.values[pos_m | neg_m]
            y_sub = pop_df["flare"].values[sub_idx].astype(np.int8)
            elig_harps.append({
                "HARPNUM": int(h),
                "n_pos": n_p,
                "n_neg": n_n,
                "aucs": {
                    "xgboost": float(roc_auc_score(y_sub, sc_xgb[sub_idx])),
                    "brf": float(roc_auc_score(y_sub, sc_brf[sub_idx])),
                    "USFLUX": float(roc_auc_score(y_sub, usflux[sub_idx])),
                },
            })

    n_el = len(elig_harps)
    rng_w = np.random.default_rng(seed)
    draws_w = rng_w.integers(0, n_el, size=(n_boot, n_el))
    wh_preds = ["xgboost", "brf", "USFLUX"]
    wh_vecs = {p: np.array([r["aucs"][p] for r in elig_harps], dtype=np.float64) for p in wh_preds}
    wh_summary = {}
    for p in wh_preds:
        vals = wh_vecs[p]
        b_means = np.array([vals[draws_w[b]].mean() for b in range(n_boot)], dtype=np.float64)
        wh_summary[p] = {
            "mean": float(vals.mean()),
            "ci95": ci95(b_means),
            "median": float(np.median(vals)),
            "count_gt_0_7": int((vals > 0.7).sum()),
            "share_gt_0_7": float((vals > 0.7).mean()),
        }

    wh_paired = {}
    for pname, ma, mb in [("xgboost_minus_USFLUX", "xgboost", "USFLUX"), ("brf_minus_USFLUX", "brf", "USFLUX")]:
        dvec = wh_vecs[ma] - wh_vecs[mb]
        b_diffs = np.array([dvec[draws_w[b]].mean() for b in range(n_boot)], dtype=np.float64)
        ci = ci95(b_diffs)
        wh_paired[pname] = {
            "point_mean_diff": float(dvec.mean()),
            "ci95": ci,
            "excludes_zero": bool((ci[0] > 0.0) or (ci[1] < 0.0)),
            "n_wins": int((dvec > 0.0).sum()),
            "n_harps": n_el,
        }

    return {
        "population": pop_name,
        "summary": {
            "rows": int(len(pop_df)),
            "positives": int(y.sum()),
            "negatives": int((y == 0).sum()),
            "prevalence": float(y.mean()),
            "harps": int(n_h),
            "flaring_harps": int(is_fl_h.sum()),
            "non_flaring_harps": int((~is_fl_h).sum()),
            "n_boot": n_boot,
            "n_boot_skipped": skipped,
        },
        "metrics": metrics_out,
        "paired_tss_differences": paired_tss_diffs,
        "paired_rank_metrics_xgb_minus_brf": paired_rank_metrics,
        "region_first_row_auc": region_first_row_auc,
        "restricted_first_flare_within_harp_auc": {
            "n_eligible_harps": n_el,
            "eligible_harps": elig_harps,
            "summary": wh_summary,
            "paired_differences": wh_paired,
        },
    }


def make_figures(
    te_df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float | None],
    models: list[str],
):
    y_te = te_df["flare"].values.astype(np.int8)
    g_te = te_df["HARPNUM"].values.astype(np.int64)
    t_rec = te_df["T_REC"].values

    # 1. Timeline figure (HARPs 5298, 5653, 5233, 5446)
    lab_sources = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "NOAA_AR", "NOAA_ARS"])
    umap = build_union_harp_map(lab_sources)
    flares = pd.read_parquet(FLARE_PATH)
    flares["cls"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl_mx = flares[flares["cls"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].drop_duplicates(
        subset=["event_starttime", "fl_goescls", "ar_noaanum"]
    ).copy()
    ev_harps = fl_mx.merge(umap, left_on="ar_noaanum", right_on="AR", how="inner")

    target_harps = [5298, 5653, 5233, 5446]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    thr_xgb = thresholds["xgboost"]
    thr_brf = thresholds["brf"]
    for ax, h in zip(axes.flat, target_harps):
        m_h = g_te == h
        ts_h = t_rec[m_h]
        order = np.argsort(ts_h)
        ts_ord = pd.to_datetime(ts_h[order])
        ax.plot(ts_ord, scores["xgboost"][m_h][order], label="xgboost", color=MODEL_COLORS["xgboost"], lw=1.1, alpha=0.9)
        ax.plot(ts_ord, scores["brf"][m_h][order], label="brf", color=MODEL_COLORS["brf"], lw=1.1, alpha=0.85)
        ax.axhline(thr_xgb, color=MODEL_COLORS["xgboost"], ls="--", lw=1.0, label=f"xgboost thr ({thr_xgb:.2f})")
        ax.axhline(thr_brf, color=MODEL_COLORS["brf"], ls="--", lw=1.0, label=f"brf thr ({thr_brf:.2f})")
        h_evs = ev_harps[ev_harps["HARPNUM"] == h].sort_values("event_starttime")
        for k_ev, (_, ev_row) in enumerate(h_evs.iterrows()):
            lbl_ev = "M/X flare" if k_ev == 0 else None
            ax.axvline(pd.Timestamp(ev_row["event_starttime"]), color="#000000", ls=":", lw=0.9, alpha=0.7, label=lbl_ev)
        n_pos_h = int((y_te[m_h] == 1).sum())
        ax.set_title(f"HARP {h} ({int(m_h.sum())} rows, {n_pos_h} pos, {len(h_evs)} M/X flares)")
        ax.set_ylim(-0.02, 1.04)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("Predicted Score")
    axes[1, 0].set_ylabel("Predicted Score")
    axes[0, 0].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.suptitle("Protocol B Scores Over Time: XGBoost & BRF on Selected HARPs", fontsize=12)
    fig.tight_layout()
    p_timelines = os.path.join(FIG_DIR, "harp_timelines.png")
    fig.savefig(p_timelines, dpi=150)
    plt.close(fig)

    # 2. ROC Curves (fixed colour per model for lines and markers)
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for m in models:
        c = MODEL_COLORS[m]
        yp = preds[m]
        ys = scores[m]
        _, rec_m, fpr_m, _ = compute_tss(y_te, yp)
        if thresholds[m] is not None and m != "usflux_tuned":
            fpr_c, tpr_c, _ = roc_curve(y_te, ys)
            auc_v = roc_auc_score(y_te, ys)
            ax.plot(fpr_c, tpr_c, color=c, lw=1.6, label=f"{m} (AUC={auc_v:.3f})")
            ax.scatter([fpr_m], [rec_m], color=c, edgecolor="black", s=45, zorder=5)
        else:
            ax.scatter([fpr_m], [rec_m], color=c, edgecolor="black", s=75, marker="D", zorder=6,
                       label=f"{m} (FPR={fpr_m:.3f}, TPR={rec_m:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Protocol B ROC Curves (Markers = Fixed Threshold Operating Points)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p_roc = os.path.join(FIG_DIR, "roc_curves.png")
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)

    # 3. PR Curves (fixed colour per model for lines and markers)
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    prev = float(y_te.mean())
    for m in models:
        c = MODEL_COLORS[m]
        yp = preds[m]
        ys = scores[m]
        _, rec_m, _, prec_m = compute_tss(y_te, yp)
        if thresholds[m] is not None and m != "usflux_tuned":
            prec_c, rec_c, _ = precision_recall_curve(y_te, ys)
            ap_v = average_precision_score(y_te, ys)
            ax.plot(rec_c, prec_c, color=c, lw=1.6, label=f"{m} (AP={ap_v:.3f})")
            ax.scatter([rec_m], [prec_m], color=c, edgecolor="black", s=45, zorder=5)
        else:
            ax.scatter([rec_m], [prec_m], color=c, edgecolor="black", s=75, marker="D", zorder=6,
                       label=f"{m} (Rec={rec_m:.3f}, Prec={prec_m:.3f})")
    ax.axhline(prev, color="k", ls="--", lw=0.8, alpha=0.6, label=f"No-skill prevalence ({prev:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Protocol B Precision-Recall Curves (Markers = Fixed Thresholds)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p_pr = os.path.join(FIG_DIR, "pr_curves.png")
    fig.savefig(p_pr, dpi=150)
    plt.close(fig)
    return {"harp_timelines": p_timelines, "roc_curves": p_roc, "pr_curves": p_pr}


def main():
    os.makedirs(STAGE6_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    with open(os.path.join(STAGE3_DIR, "results.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)

    # Load usable dataset and Protocol B split via stage3b_lib (same as stage3b_run.py)
    usable, _, _ = load_usable_dataset()
    trB, teB, drB = get_protocol_b_split(usable)
    assert len(trB) == 358135 and len(teB) == 343573

    # Assert disjoint AR sets between Protocol B train and test and print AR counts
    lab_sources = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "NOAA_AR", "NOAA_ARS"])
    union_map = build_union_harp_map(lab_sources)
    harp_to_ars = union_map.groupby("HARPNUM")["AR"].apply(set).to_dict()

    tr_harps = set(usable.iloc[trB]["HARPNUM"].unique().tolist())
    te_harps = set(usable.iloc[teB]["HARPNUM"].unique().tolist())
    ars_tr = {int(ar) for h in tr_harps for ar in harp_to_ars.get(h, set())}
    ars_te = {int(ar) for h in te_harps for ar in harp_to_ars.get(h, set())}
    ars_overlap = sorted(ars_tr & ars_te)
    assert len(ars_overlap) == 0, f"Train/Test AR overlap detected: {ars_overlap}"
    print(f"Protocol B AR check: Train ARs={len(ars_tr)}, Test ARs={len(ars_te)}, Overlap={len(ars_overlap)}")

    # Load saved predictions & assert TSS reproduction (tol 1e-9)
    stored_models = list(s3["protocol_b"]["metrics"].keys())
    te_df = usable.iloc[teB][["HARPNUM", "T_REC", "flare", "prior_mx_flares", "USFLUX"]].copy().reset_index(drop=True)
    y_te = te_df["flare"].values.astype(np.int8)

    preds = {}
    scores = {}
    thresholds = {}
    for m in stored_models:
        npz = np.load(os.path.join(TASKS_DIR, f"B_r0_f0_{m}.npz"))
        yp = npz["y_pred"].astype(np.int8)
        ys = npz["y_score"].astype(np.float64)
        tss, _, _, _ = compute_tss(y_te, yp)
        assert abs(tss - s3["protocol_b"]["metrics"][m]["tss"]) < 1e-9, f"{m}: {tss} != {s3['protocol_b']['metrics'][m]['tss']}"
        preds[m] = yp
        scores[m] = ys
        thresholds[m] = s3["protocol_b"]["metrics"][m]["threshold"]
    print("Verified all 7 stored Protocol B predictions reproduce stage3/results.json TSS (<1e-9).")

    # Tuned USFLUX baseline on training rows over 197 quantiles (0.01 to 0.99)
    usflux_tr = usable["USFLUX"].values[trB].astype(np.float64)
    y_tr = usable["flare"].values[trB].astype(np.int8)
    quantiles = np.linspace(0.01, 0.99, 197)
    cand_thrs = np.quantile(usflux_tr, quantiles)
    best_tss_tr = -2.0
    best_q = None
    best_thr_usflux = None
    for q, t in zip(quantiles, cand_thrs):
        tss_q, _, _, _ = compute_tss(y_tr, (usflux_tr > t).astype(np.int8))
        if tss_q > best_tss_tr:
            best_tss_tr = float(tss_q)
            best_q = float(round(float(q), 4))
            best_thr_usflux = float(t)

    yp_utuned = (te_df["USFLUX"].values.astype(np.float64) > best_thr_usflux).astype(np.int8)
    preds["usflux_tuned"] = yp_utuned
    scores["usflux_tuned"] = yp_utuned.astype(np.float64)
    thresholds["usflux_tuned"] = best_thr_usflux
    print(f"Tuned USFLUX threshold: {best_thr_usflux:.6e} (train quantile={best_q:.3f}, train TSS={best_tss_tr:.4f})")

    models = [
        "persistence",
        "usflux_median",
        "usflux_tuned",
        "logreg_usflux_rvalue",
        "xgboost",
        "brf",
        "xgb_plus_prior",
        "xgb_no_lat",
    ]

    # Define has_ar as in stage5_analyze.py
    has_ar_set = compute_has_ar_set()
    has_ar_mask = te_df["HARPNUM"].isin(has_ar_set).values
    all_mask = np.ones(len(te_df), dtype=bool)

    pop_all = evaluate_population(
        "all_test_rows", te_df, all_mask, preds, scores, thresholds, models, n_boot=2000, seed=0
    )
    pop_ar = evaluate_population(
        "has_ar_true_only",
        te_df.loc[has_ar_mask].copy().reset_index(drop=True),
        has_ar_mask,
        preds,
        scores,
        thresholds,
        models,
        n_boot=2000,
        seed=0,
    )

    figs = make_figures(te_df, preds, scores, thresholds, models)

    out = {
        "ar_disjoint_check": {
            "train_ars": len(ars_tr),
            "test_ars": len(ars_te),
            "overlap_ars": len(ars_overlap),
        },
        "tuned_usflux_baseline": {
            "n_quantiles": len(quantiles),
            "quantile_min": float(quantiles[0]),
            "quantile_max": float(quantiles[-1]),
            "selected_quantile": best_q,
            "threshold_maxwell": best_thr_usflux,
            "train_tss": best_tss_tr,
        },
        "model_order": models,
        "model_colors": MODEL_COLORS,
        "populations": {
            "all_test_rows": pop_all,
            "has_ar_true_only": pop_ar,
        },
        "figures": figs,
    }

    out_json = os.path.join(STAGE6_DIR, "stage6_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_json} and 3 PNGs in {FIG_DIR}")


if __name__ == "__main__":
    main()
