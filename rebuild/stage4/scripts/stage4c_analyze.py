import json
import os
import sys
import numpy as np

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
STAGE4_DIR = os.path.join(BASE, "rebuild", "stage4")


def main():
    in_path = os.path.join(STAGE4_DIR, "stage4b_results.json")
    with open(in_path, "r", encoding="utf-8") as f:
        s4b = json.load(f)

    t1 = s4b["table1_all_neg_vs_pos"]
    t2 = s4b["table2_pre24h_neg_vs_pos"]
    n_h = t1["n_eligible_harps"]
    assert n_h == 29
    n_boot = 2000
    seed = 0

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_h, size=(n_boot, n_h))

    pairs = [
        ("xgboost_minus_USFLUX", "xgboost", "USFLUX"),
        ("brf_minus_USFLUX", "brf", "USFLUX"),
        ("xgb_no_lat_minus_USFLUX", "xgb_no_lat", "USFLUX"),
        ("xgboost_minus_logreg", "xgboost", "logreg_usflux_rvalue"),
        ("brf_minus_logreg", "brf", "logreg_usflux_rvalue"),
    ]

    auc_vecs = {
        p: np.array([r["aucs"][p] for r in t1["per_harp"]], dtype=np.float64)
        for p in s4b["predictors"]
    }

    paired_diffs = {}
    for pname, ma, mb in pairs:
        diff_vec = auc_vecs[ma] - auc_vecs[mb]
        boot_diffs = np.array([diff_vec[draws[b]].mean() for b in range(n_boot)], dtype=np.float64)
        lo, hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
        paired_diffs[pname] = {
            "point_mean_diff": float(diff_vec.mean()),
            "boot_mean_diff": float(boot_diffs.mean()),
            "ci95": [lo, hi],
            "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            "n_wins": int((diff_vec > 0.0).sum()),
            "n_harps": n_h,
        }

    # First-flare table excluding degenerate hours_since_first
    first_flare_preds = [p for p in s4b["predictors"] if p != "hours_since_first"]
    first_flare_table = {
        "n_eligible_harps": t2["n_eligible_harps"],
        "dropped_predictor": {
            "name": "hours_since_first",
            "reason": "Degenerate by construction (AUC=1.000 on all 20 HARPs because every negative row T_REC < first_pos - 24h strictly precedes every positive row).",
        },
        "summary": {p: t2["summary"][p] for p in first_flare_preds},
    }

    out = {
        "source": in_path,
        "n_boot": n_boot,
        "seed": seed,
        "all_negatives_n_harps": n_h,
        "paired_auc_diffs": paired_diffs,
        "first_flare_clean": first_flare_table,
    }
    out_path = os.path.join(STAGE4_DIR, "stage4c_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for pname, pdv in paired_diffs.items():
        print(f"{pname:26s}: {pdv['point_mean_diff']:+.3f} [{pdv['ci95'][0]:+.3f}, {pdv['ci95'][1]:+.3f}] excl0={pdv['excludes_zero']} (wins={pdv['n_wins']}/{n_h})")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
