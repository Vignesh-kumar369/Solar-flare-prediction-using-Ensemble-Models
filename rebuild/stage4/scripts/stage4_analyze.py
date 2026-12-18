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
    FEAT_FULL_PATH,
    LAB_FULL_PATH,
    FLARE_PATH,
    build_union_harp_map,
    compute_tss,
    get_protocol_b_split,
)

STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")
STAGE4_DIR = os.path.join(BASE, "rebuild", "stage4")
FIG_DIR = os.path.join(STAGE4_DIR, "figures")
TASKS_DIR = os.path.join(STAGE3_DIR, "tasks")


def main():
    os.makedirs(STAGE4_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    with open(os.path.join(STAGE3_DIR, "results.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)

    models = list(s3["protocol_b"]["metrics"].keys())

    # Load ONLY required columns
    feat = pd.read_parquet(
        FEAT_FULL_PATH,
        columns=["HARPNUM", "T_REC", "flare", "excluded_label_window"],
    )
    usable = feat[feat["excluded_label_window"] == False].copy().reset_index(drop=True)
    lab = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "T_REC"])
    usable["harp_first_utc"] = usable["HARPNUM"].map(lab.groupby("HARPNUM")["T_REC"].min())
    _, teB, _ = get_protocol_b_split(usable)

    te_df = usable.iloc[teB][["HARPNUM", "T_REC", "flare"]].copy().reset_index(drop=True)
    y_true = te_df["flare"].values.astype(np.int8)
    g_harp = te_df["HARPNUM"].values.astype(np.int64)
    t_rec = te_df["T_REC"].values

    assert len(te_df) == 343573 and int(y_true.sum()) == 7280

    # Load saved predictions & assert exact TSS + confusion matrix reproduction
    preds = {}
    scores = {}
    thresholds = {}
    for m in models:
        npz = np.load(os.path.join(TASKS_DIR, f"B_r0_f0_{m}.npz"))
        yp = npz["y_pred"].astype(np.int8)
        ys = npz["y_score"].astype(np.float64)
        assert len(yp) == len(te_df) and len(ys) == len(te_df)
        tss, rec, fpr, prec = compute_tss(y_true, yp)
        stored_m = s3["protocol_b"]["metrics"][m]
        assert abs(tss - stored_m["tss"]) < 1e-9, f"{m}: {tss} != {stored_m['tss']}"
        preds[m] = yp
        scores[m] = ys
        thresholds[m] = stored_m["threshold"]
    print("Verified all 7 Protocol B predictions reproduce results.json TSS (<1e-9).")

    # Group Test B HARPs
    uniq_harps = np.unique(g_harp)
    n_h = len(uniq_harps)
    harp_to_idx = {int(h): i for i, h in enumerate(uniq_harps)}
    row_h_idx = np.array([harp_to_idx[int(h)] for h in g_harp], dtype=np.int64)

    pos_per_h = np.bincount(row_h_idx, weights=(y_true == 1).astype(np.int64), minlength=n_h)
    neg_per_h = np.bincount(row_h_idx, weights=(y_true == 0).astype(np.int64), minlength=n_h)
    tot_per_h = pos_per_h + neg_per_h
    is_flaring_h = pos_per_h > 0
    is_nonflaring_h = pos_per_h == 0
    assert int(is_flaring_h.sum()) == 29 and int(is_nonflaring_h.sum()) == 580
    assert (neg_per_h[is_nonflaring_h] > 0).all()

    # 1. Where false alarms sit + HARP-level detection
    pos_df = te_df[te_df["flare"] == 1].groupby("HARPNUM")["T_REC"].agg(["min", "max"])
    te_df["h_first_pos"] = te_df["HARPNUM"].map(pos_df["min"])
    te_df["h_last_pos"] = te_df["HARPNUM"].map(pos_df["max"])

    m_neg = y_true == 0
    m_h_nonfl = m_neg & te_df["h_first_pos"].isna().values
    m_h_before = m_neg & te_df["h_first_pos"].notna().values & (te_df["T_REC"] < te_df["h_first_pos"]).values
    m_h_between = m_neg & te_df["h_first_pos"].notna().values & (te_df["T_REC"] > te_df["h_first_pos"]).values & (te_df["T_REC"] < te_df["h_last_pos"]).values
    m_h_after = m_neg & te_df["h_first_pos"].notna().values & (te_df["T_REC"] > te_df["h_last_pos"]).values
    assert int((m_h_nonfl | m_h_before | m_h_between | m_h_after).sum()) == int(m_neg.sum())
    assert int(m_h_nonfl.sum()) + int(m_h_before.sum()) + int(m_h_between.sum()) + int(m_h_after.sum()) == int(m_neg.sum())

    buckets = [
        ("non_flaring_harps", m_h_nonfl),
        ("flaring_before_first_pos", m_h_before),
        ("flaring_between_first_last_pos", m_h_between),
        ("flaring_after_last_pos", m_h_after),
    ]
    bucket_rows = {bname: int(bmask.sum()) for bname, bmask in buckets}

    false_alarm_loc = {}
    harp_level = {}
    for m in models:
        yp = preds[m]
        ys = scores[m]
        loc = {}
        for bname, bmask in buckets:
            nr = int(bmask.sum())
            fp = int(((yp == 1) & bmask).sum())
            loc[bname] = {"rows": nr, "fp": fp, "fpr": float(fp / nr) if nr > 0 else 0.0}
        false_alarm_loc[m] = loc

        # HARP-level metrics
        max_sc_h = np.full(n_h, -np.inf, dtype=np.float64)
        np.maximum.at(max_sc_h, row_h_idx, ys)
        h_auc = float(roc_auc_score(is_flaring_h.astype(np.int8), max_sc_h))
        flagged_per_h = np.bincount(row_h_idx, weights=(yp == 1).astype(np.int64), minlength=n_h)
        frac_flagged_h = flagged_per_h / tot_per_h
        harp_level[m] = {
            "max_score_roc_auc": h_auc,
            "is_hard_label_baseline": thresholds[m] is None,
            "flaring_any_above": int((flagged_per_h[is_flaring_h] >= 1).sum()),
            "nonflaring_any_above": int((flagged_per_h[is_nonflaring_h] >= 1).sum()),
            "flaring_ge10pct": int((frac_flagged_h[is_flaring_h] >= 0.10).sum()),
            "nonflaring_ge10pct": int((frac_flagged_h[is_nonflaring_h] >= 0.10).sum()),
        }

    # Shared 2,000 HARP bootstrap draws (seed 0)
    n_boot = 2000
    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_h, size=(n_boot, n_h))

    # Precompute per-HARP TP, FP, recall, FPR
    tp_h = {}
    fp_h = {}
    rec_h = {}
    fpr_h = {}
    for m in models:
        yp = preds[m]
        tp_h[m] = np.bincount(row_h_idx, weights=((y_true == 1) & (yp == 1)).astype(np.int64), minlength=n_h)
        fp_h[m] = np.bincount(row_h_idx, weights=((y_true == 0) & (yp == 1)).astype(np.int64), minlength=n_h)
        rec_h[m] = np.where(is_flaring_h, tp_h[m] / np.maximum(pos_per_h, 1), 0.0)
        fpr_h[m] = np.where(is_nonflaring_h, fp_h[m] / np.maximum(neg_per_h, 1), 0.0)

    # 2. Paired TSS differences + 3. HARP-equal-weighted TSS
    row_tss_boot = {m: [] for m in models}
    eq_tss_boot = {m: [] for m in models}
    skipped_row = 0
    skipped_eq = 0

    for b in range(n_boot):
        d = draws[b]
        p_tot = float(pos_per_h[d].sum())
        n_tot = float(neg_per_h[d].sum())
        if p_tot > 0.0 and n_tot > 0.0:
            for m in models:
                row_tss_boot[m].append(float(tp_h[m][d].sum() / p_tot - fp_h[m][d].sum() / n_tot))
        else:
            skipped_row += 1

        n_fl_d = int(is_flaring_h[d].sum())
        n_nf_d = int(is_nonflaring_h[d].sum())
        if n_fl_d > 0 and n_nf_d > 0:
            for m in models:
                m_rec = float(rec_h[m][d][is_flaring_h[d]].sum() / n_fl_d)
                m_fpr = float(fpr_h[m][d][is_nonflaring_h[d]].sum() / n_nf_d)
                eq_tss_boot[m].append(m_rec - m_fpr)
        else:
            skipped_eq += 1

    pair_defs = [
        ("xgboost_minus_logreg", "xgboost", "logreg_usflux_rvalue"),
        ("brf_minus_logreg", "brf", "logreg_usflux_rvalue"),
        ("logreg_minus_persistence", "logreg_usflux_rvalue", "persistence"),
        ("usflux_median_minus_persistence", "usflux_median", "persistence"),
        ("xgb_no_lat_minus_brf", "xgb_no_lat", "brf"),
    ]
    paired_tss_diffs = {}
    for pname, ma, mb in pair_defs:
        pt = s3["protocol_b"]["metrics"][ma]["tss"] - s3["protocol_b"]["metrics"][mb]["tss"]
        arr = np.asarray(row_tss_boot[ma]) - np.asarray(row_tss_boot[mb])
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        paired_tss_diffs[pname] = {
            "point_diff": float(pt),
            "boot_mean": float(arr.mean()),
            "ci95": [lo, hi],
            "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            "n_valid": n_boot - skipped_row,
            "n_skipped": skipped_row,
        }

    harp_eq_tss = {}
    for m in models:
        mean_rec = float(rec_h[m][is_flaring_h].mean())
        mean_fpr = float(fpr_h[m][is_nonflaring_h].mean())
        pt_eq = mean_rec - mean_fpr
        arr = np.asarray(eq_tss_boot[m])
        harp_eq_tss[m] = {
            "mean_flaring_recall": mean_rec,
            "mean_nonflaring_fpr": mean_fpr,
            "harp_equal_tss": float(pt_eq),
            "boot_mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "n_valid": n_boot - skipped_eq,
            "n_skipped": skipped_eq,
        }

    # 4. Flare-event metrics
    lab_sources = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "NOAA_AR", "NOAA_ARS"])
    umap = build_union_harp_map(lab_sources)
    umap_te = umap[umap["HARPNUM"].isin(set(uniq_harps.tolist()))].drop_duplicates()

    flares = pd.read_parquet(FLARE_PATH)
    flares["cls"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl_mx = flares[flares["cls"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].drop_duplicates(
        subset=["event_starttime", "fl_goescls", "ar_noaanum"]
    ).copy()

    # Catalog flares in 2015 test year (2015-01-01 .. 2015-12-31) matching a Test B usable HARP
    fl_2015 = fl_mx[
        (fl_mx["event_starttime"] >= pd.Timestamp("2015-01-01 00:00:00"))
        & (fl_mx["event_starttime"] <= pd.Timestamp("2015-12-31 23:59:59"))
    ].copy()
    ev_all_2015 = fl_2015.merge(umap_te, left_on="ar_noaanum", right_on="AR", how="inner").sort_values(
        ["event_starttime", "HARPNUM"]
    ).reset_index(drop=True)

    # Index Test B row positions per HARPNUM
    harp_row_slice = {}
    for h in uniq_harps:
        idx_h = np.where(g_harp == h)[0]
        harp_row_slice[int(h)] = (idx_h, t_rec[idx_h])

    obs_events = []
    zero_row_events = []
    for _, er in ev_all_2015.iterrows():
        h = int(er["HARPNUM"])
        t_ev = pd.Timestamp(er["event_starttime"])
        t_lo = np.datetime64(t_ev - pd.Timedelta(hours=24))
        t_hi = np.datetime64(t_ev)
        idx_h, ts_h = harp_row_slice[h]
        in_win = (ts_h >= t_lo) & (ts_h < t_hi)
        if int(in_win.sum()) > 0:
            obs_events.append((h, t_ev, str(er["fl_goescls"]), idx_h[in_win], ts_h[in_win]))
        else:
            zero_row_events.append((h, str(t_ev), str(er["fl_goescls"])))

    ev_per_h = np.zeros(n_h, dtype=np.int64)
    for h, _, _, _, _ in obs_events:
        ev_per_h[harp_to_idx[h]] += 1

    flare_event_metrics = {}
    for m in models:
        yp = preds[m]
        hits_per_h = np.zeros(n_h, dtype=np.int64)
        lead_hours_hit = []
        n_hits = 0
        for h, t_ev, _, w_idx, w_ts in obs_events:
            flagged = yp[w_idx] == 1
            if flagged.any():
                n_hits += 1
                hits_per_h[harp_to_idx[h]] += 1
                t_first = pd.Timestamp(w_ts[flagged].min())
                lead_h = (t_ev - t_first).total_seconds() / 3600.0
                assert 0.0 < lead_h <= 24.0
                lead_hours_hit.append(float(lead_h))

        boot_hr = []
        sk_ev = 0
        for b in range(n_boot):
            d = draws[b]
            e_tot = int(ev_per_h[d].sum())
            if e_tot == 0:
                sk_ev += 1
                continue
            boot_hr.append(float(hits_per_h[d].sum() / e_tot))
        hr_arr = np.asarray(boot_hr)
        flare_event_metrics[m] = {
            "n_observable_events": len(obs_events),
            "hits": n_hits,
            "hit_rate": float(n_hits / len(obs_events)),
            "boot_mean": float(hr_arr.mean()),
            "ci95": [float(np.percentile(hr_arr, 2.5)), float(np.percentile(hr_arr, 97.5))],
            "n_skipped": sk_ev,
            "hit_rate_over_all_2015_matched": float(n_hits / len(ev_all_2015)),
            "median_earliest_lead_hours": float(np.median(lead_hours_hit)) if lead_hours_hit else None,
        }

    # 5. Generate PNG Figures
    # Fig 1: 2x2 timelines for HARPs 5298, 5653, 5233, 5446
    ev_all_for_plot = fl_mx.merge(umap_te, left_on="ar_noaanum", right_on="AR", how="inner")
    target_harps = [5298, 5653, 5233, 5446]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    thr_xgb = thresholds["xgboost"]
    thr_brf = thresholds["brf"]
    for ax, h in zip(axes.flat, target_harps):
        idx_h, ts_h = harp_row_slice[h]
        order = np.argsort(ts_h)
        ts_ord = pd.to_datetime(ts_h[order])
        ax.plot(ts_ord, scores["xgboost"][idx_h[order]], label="XGBoost", color="#1f77b4", lw=1.1, alpha=0.9)
        ax.plot(ts_ord, scores["brf"][idx_h[order]], label="BRF", color="#ff7f0e", lw=1.1, alpha=0.85)
        ax.axhline(thr_xgb, color="#1f77b4", ls="--", lw=0.9, label=f"XGB thr ({thr_xgb:.2f})")
        ax.axhline(thr_brf, color="#ff7f0e", ls="--", lw=0.9, label=f"BRF thr ({thr_brf:.2f})")
        h_evs = ev_all_for_plot[ev_all_for_plot["HARPNUM"] == h].sort_values("event_starttime")
        for k_ev, (_, ev_row) in enumerate(h_evs.iterrows()):
            t_ev = pd.Timestamp(ev_row["event_starttime"])
            lbl_ev = "M/X flare" if k_ev == 0 else None
            ax.axvline(t_ev, color="#d62728", ls=":", lw=1.0, alpha=0.85, label=lbl_ev)
        n_pos_h = int((y_true[idx_h] == 1).sum())
        ax.set_title(f"HARP {h} ({len(idx_h)} rows, {n_pos_h} pos, {len(h_evs)} M/X flares)")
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

    # Fig 2: ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for m in models:
        ys = scores[m]
        yp = preds[m]
        _, rec_m, fpr_m, _ = compute_tss(y_true, yp)
        if thresholds[m] is not None:
            fpr_c, tpr_c, _ = roc_curve(y_true, ys)
            auc_v = roc_auc_score(y_true, ys)
            ax.plot(fpr_c, tpr_c, lw=1.6, label=f"{m} (AUC={auc_v:.3f})")
            ax.scatter([fpr_m], [rec_m], s=32, zorder=5)
        else:
            ax.scatter([fpr_m], [rec_m], s=70, marker="D", zorder=6, label=f"{m} (hard, FPR={fpr_m:.3f}, TPR={rec_m:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Protocol B ROC Curves (Dots = Fixed Threshold Operating Points)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p_roc = os.path.join(FIG_DIR, "roc_curves.png")
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)

    # Fig 3: PR Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    prev = float(y_true.mean())
    for m in models:
        ys = scores[m]
        yp = preds[m]
        _, rec_m, _, prec_m = compute_tss(y_true, yp)
        if thresholds[m] is not None:
            prec_c, rec_c, _ = precision_recall_curve(y_true, ys)
            ap_v = average_precision_score(y_true, ys)
            ax.plot(rec_c, prec_c, lw=1.6, label=f"{m} (AP={ap_v:.3f})")
            ax.scatter([rec_m], [prec_m], s=32, zorder=5)
        else:
            ax.scatter([rec_m], [prec_m], s=70, marker="D", zorder=6, label=f"{m} (hard, Rec={rec_m:.3f}, Prec={prec_m:.3f})")
    ax.axhline(prev, color="k", ls="--", lw=0.8, alpha=0.6, label=f"No-skill prevalence ({prev:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Protocol B Precision-Recall Curves (Dots = Fixed Thresholds)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p_pr = os.path.join(FIG_DIR, "pr_curves.png")
    fig.savefig(p_pr, dpi=150)
    plt.close(fig)

    out = {
        "source_results_json": os.path.join(STAGE3_DIR, "results.json"),
        "test_b_summary": {
            "rows": int(len(te_df)),
            "positives": int(y_true.sum()),
            "negatives": int(m_neg.sum()),
            "harps": int(n_h),
            "flaring_harps": int(is_flaring_h.sum()),
            "non_flaring_harps": int(is_nonflaring_h.sum()),
            "negative_bucket_rows": bucket_rows,
        },
        "thresholds": thresholds,
        "false_alarm_locations": false_alarm_loc,
        "harp_level": harp_level,
        "paired_tss_differences": paired_tss_diffs,
        "harp_equal_weighted_tss": harp_eq_tss,
        "flare_events_summary": {
            "total_2015_matched_events": int(len(ev_all_2015)),
            "observable_2015_events": int(len(obs_events)),
            "unobservable_zero_row_events": [
                {"HARPNUM": h, "event_starttime": t, "fl_goescls": c} for h, t, c in zero_row_events
            ],
            "metrics": flare_event_metrics,
        },
        "figures": {
            "harp_timelines": p_timelines,
            "roc_curves": p_roc,
            "pr_curves": p_pr,
        },
    }
    out_json = os.path.join(STAGE4_DIR, "stage4_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Buckets: {bucket_rows}")
    print(f"Paired diffs (skipped={skipped_row}): " + ", ".join(f"{k}={v['point_diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for k, v in paired_tss_diffs.items()))
    print(f"HARP-eq TSS (skipped={skipped_eq}): " + ", ".join(f"{m}={harp_eq_tss[m]['harp_equal_tss']:.3f}" for m in models))
    print(f"Flare events: 2015 matched={len(ev_all_2015)}, observable(>0 rows in [T-24h,T))={len(obs_events)}, zero-row={len(zero_row_events)}")
    print("XGB event hit rate:", round(flare_event_metrics["xgboost"]["hit_rate"], 3), "BRF:", round(flare_event_metrics["brf"]["hit_rate"], 3))
    print(f"Saved {out_json} and 3 PNGs in {FIG_DIR}")


if __name__ == "__main__":
    main()
