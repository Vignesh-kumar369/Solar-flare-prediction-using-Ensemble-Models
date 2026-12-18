import os
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
OLD_LAB = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
NEW_LAB = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_17 = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]

# 1. Reconstruct exact 39 (inf or >1000x) and 5 (20x..1000x) keys from Stage 2c on old labeled_dataset.parquet
old_df = pd.read_parquet(OLD_LAB)
old_infcut = np.zeros(len(old_df), dtype=bool)
old_mid20 = np.zeros(len(old_df), dtype=bool)
for c in BASE_17:
    s = old_df[c].values
    fin = s[np.isfinite(s)]
    sc = max(abs(float(np.quantile(fin, 0.001))), abs(float(np.quantile(fin, 0.999))))
    old_infcut |= np.isinf(s) | (np.isfinite(s) & (np.abs(s) > 1000.0 * sc))
    old_mid20 |= np.isfinite(s) & (np.abs(s) > 20.0 * sc) & (np.abs(s) <= 1000.0 * sc)

keys_39 = set(zip(old_df.loc[old_infcut, "HARPNUM"], old_df.loc[old_infcut, "T_REC_TAI"]))
keys_5 = set(zip(old_df.loc[old_mid20, "HARPNUM"], old_df.loc[old_mid20, "T_REC_TAI"]))
print(f"Stage 2c keys: 39-set={len(keys_39)}, 5-set={len(keys_5)}, overlap={len(keys_39 & keys_5)}")

# 2. Test neighbor-based cleaning on labeled_dataset_full.parquet
df = pd.read_parquet(NEW_LAB)
df = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
harps = df["HARPNUM"].values

flagged_any = np.zeros(len(df), dtype=bool)
for c in BASE_17:
    s = df[c].values.astype(np.float64)
    fin_mask = np.isfinite(s)
    p999_abs = float(np.quantile(np.abs(s[fin_mask]), 0.999))

    s_abs_fin = np.where(fin_mask, np.abs(s), np.nan)
    n = len(s)
    nbrs = np.full((n, 10), np.nan, dtype=np.float64)
    col_idx = 0
    for k in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        if k < 0:
            shift_n = -k
            same_h = harps[shift_n:] == harps[:-shift_n]
            nbrs[shift_n:, col_idx] = np.where(same_h, s_abs_fin[:-shift_n], np.nan)
        else:
            same_h = harps[:-k] == harps[k:]
            nbrs[:-k, col_idx] = np.where(same_h, s_abs_fin[k:], np.nan)
        col_idx += 1

    # Suppress all-NaN slice warning cleanly
    has_any_nbr = np.any(np.isfinite(nbrs), axis=1)
    nbr_med = np.full(n, np.nan, dtype=np.float64)
    nbr_med[has_any_nbr] = np.nanmedian(nbrs[has_any_nbr], axis=1)

    nonfin = ~fin_mask
    nbr_out = fin_mask & has_any_nbr & (np.abs(s) > 20.0 * nbr_med) & (np.abs(s) > p999_abs)
    flag_c = nonfin | nbr_out
    flagged_any |= flag_c

    s_clean = s[~flag_c]
    ratio_after = float(np.max(np.abs(s_clean)) / p999_abs)
    print(f"  {c:9s}: nonfin={int(nonfin.sum()):5d}, nbr_out={int(nbr_out.sum()):3d}, total={int(flag_c.sum()):5d}, "
          f"p99.9(|v|)={p999_abs:10.4e}, after max|v|/p99.9(|v|)={ratio_after:6.2f}")

flagged_keys = set(zip(df.loc[flagged_any, "HARPNUM"], df.loc[flagged_any, "T_REC_TAI"]))
miss_39 = keys_39 - flagged_keys
miss_5 = keys_5 - flagged_keys
print(f"\nStage 2c 39-set missed: {len(miss_39)} -> {sorted(miss_39)}")
print(f"Stage 2c  5-set missed: {len(miss_5)} -> {sorted(miss_5)}")
print(f"Total rows with >=1 flagged base feature: {int(flagged_any.sum())}, positives among them: {int(df.loc[flagged_any, 'flare'].sum())}")
