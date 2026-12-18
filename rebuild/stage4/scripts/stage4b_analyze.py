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
    compute_tss,
    get_protocol_b_split,
)

STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")
STAGE4_DIR = os.path.join(BASE, "rebuild", "stage4")
TASKS_DIR = os.path.join(STAGE3_DIR, "tasks")


def summarize_table(te_df: pd.DataFrame, score_map: dict, predictors: list[str], subset_fn, n_boot: int = 2000, seed: int = 0) -> dict:
    per_harp_rows = []
    fl_harps = sorted(te_df.loc[te_df["flare"] == 1, "HARPNUM"].unique().tolist())

    for h in fl_harps:
        sub = te_df[te_df["HARPNUM"] == h]
        mask_use, n_pos, n_neg = subset_fn(sub)
        if n_pos >= 20 and n_neg >= 20:
            sub_idx = sub.index.values[mask_use]
            y_h = te_df["flare"].values[sub_idx]
            row_entry = {"HARPNUM": int(h), "n_pos": int(n_pos), "n_neg": int(n_neg), "aucs": {}}
            for p in predictors:
                sc_h = score_map[p][sub_idx]
                row_entry["aucs"][p] = float(roc_auc_score(y_h, sc_h))
            per_harp_rows.append(row_entry)

    n_eligible = len(per_harp_rows)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_eligible, size=(n_boot, n_eligible))

    summary = {}
    for p in predictors:
        vals = np.array([r["aucs"][p] for r in per_harp_rows], dtype=np.float64)
        boot_means = np.array([vals[draws[b]].mean() for b in range(n_boot)], dtype=np.float64)
        summary[p] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "share_gt_0_7": float((vals > 0.7).mean()),
            "count_gt_0_7": int((vals > 0.7).sum()),
            "mean_boot_ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        }

    return {
        "n_eligible_harps": n_eligible,
        "n_boot": n_boot,
        "seed": seed,
        "per_harp": per_harp_rows,
        "summary": summary,
    }


def main():
    with open(os.path.join(STAGE3_DIR, "results.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)

    models_4 = ["xgboost", "brf", "logreg_usflux_rvalue", "xgb_no_lat"]
    baselines_3 = ["USFLUX", "prior_mx_flares", "hours_since_first"]
    predictors = models_4 + baselines_3

    feat = pd.read_parquet(
        FEAT_FULL_PATH,
        columns=["HARPNUM", "T_REC", "flare", "USFLUX", "prior_mx_flares", "excluded_label_window"],
    )
    usable = feat[feat["excluded_label_window"] == False].copy().reset_index(drop=True)
    lab = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "T_REC"])
    usable["harp_first_utc"] = usable["HARPNUM"].map(lab.groupby("HARPNUM")["T_REC"].min())
    _, teB, _ = get_protocol_b_split(usable)

    te_df = usable.iloc[teB][["HARPNUM", "T_REC", "flare", "USFLUX", "prior_mx_flares", "harp_first_utc"]].copy().reset_index(drop=True)
    te_df["hours_since_first"] = (te_df["T_REC"] - te_df["harp_first_utc"]).dt.total_seconds() / 3600.0
    y_true = te_df["flare"].values.astype(np.int8)
    assert len(te_df) == 343573 and int(y_true.sum()) == 7280

    # Load saved Protocol B scores and verify TSS reproduction
    score_map = {}
    for m in models_4:
        npz = np.load(os.path.join(TASKS_DIR, f"B_r0_f0_{m}.npz"))
        tss, _, _, _ = compute_tss(y_true, npz["y_pred"].astype(np.int8))
        assert abs(tss - s3["protocol_b"]["metrics"][m]["tss"]) < 1e-9
        score_map[m] = npz["y_score"].astype(np.float64)
    print("Verified saved Protocol B predictions reproduce results.json TSS (<1e-9).")

    for b in baselines_3:
        score_map[b] = te_df[b].values.astype(np.float64)

    def _sub_all(sub: pd.DataFrame):
        y_s = sub["flare"].values
        return np.ones(len(sub), dtype=bool), int((y_s == 1).sum()), int((y_s == 0).sum())

    def _sub_pre24(sub: pd.DataFrame):
        y_s = sub["flare"].values
        first_pos_t = sub.loc[sub["flare"] == 1, "T_REC"].min()
        neg_m = (y_s == 0) & (sub["T_REC"].values < np.datetime64(first_pos_t - pd.Timedelta(hours=24)))
        pos_m = y_s == 1
        return (neg_m | pos_m), int(pos_m.sum()), int(neg_m.sum())

    tab1 = summarize_table(te_df, score_map, predictors, _sub_all, n_boot=2000, seed=0)
    tab2 = summarize_table(te_df, score_map, predictors, _sub_pre24, n_boot=2000, seed=0)

    out = {
        "predictors": predictors,
        "table1_all_neg_vs_pos": tab1,
        "table2_pre24h_neg_vs_pos": tab2,
    }
    out_json = os.path.join(STAGE4_DIR, "stage4b_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Table 1 (all neg vs pos): {tab1['n_eligible_harps']} eligible HARPs")
    for p in predictors:
        s = tab1["summary"][p]
        print(f"  T1 {p:20s}: mean={s['mean']:.3f} [{s['mean_boot_ci95'][0]:.3f},{s['mean_boot_ci95'][1]:.3f}], med={s['median']:.3f}, >0.7={s['count_gt_0_7']}/{tab1['n_eligible_harps']} ({s['share_gt_0_7']:.3f})")
    print(f"Table 2 (>24h pre-1st-pos neg vs pos): {tab2['n_eligible_harps']} eligible HARPs")
    for p in predictors:
        s = tab2["summary"][p]
        print(f"  T2 {p:20s}: mean={s['mean']:.3f} [{s['mean_boot_ci95'][0]:.3f},{s['mean_boot_ci95'][1]:.3f}], med={s['median']:.3f}, >0.7={s['count_gt_0_7']}/{tab2['n_eligible_harps']} ({s['share_gt_0_7']:.3f})")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
