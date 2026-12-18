import os
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
NEW_LAB = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_17 = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]

df = pd.read_parquet(NEW_LAB).sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
harps = df["HARPNUM"].values

print("=== TAIL BANDS (5x-20x and 20x-1000x of p99.9(|v|)) OVER FINITE VALUES ===")
for c in BASE_17:
    s = df[c].values.astype(np.float64)
    fin = np.isfinite(s)
    abs_s = np.abs(s)
    p999 = float(np.quantile(abs_s[fin], 0.999))

    # Compute neighbor median (abs, finite) on +-5 frames for checking 5x-20x and 20x-1000x
    sa = np.where(fin, abs_s, np.nan)
    n = len(s)
    nbrs = np.full((n, 10), np.nan)
    ci = 0
    for k in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        if k < 0:
            sn = -k
            nbrs[sn:, ci] = np.where(harps[sn:] == harps[:-sn], sa[:-sn], np.nan)
        else:
            nbrs[:-k, ci] = np.where(harps[:-k] == harps[k:], sa[k:], np.nan)
        ci += 1
    has_nbr = np.any(np.isfinite(nbrs), axis=1)
    med = np.full(n, np.nan)
    med[has_nbr] = np.nanmedian(nbrs[has_nbr], axis=1)

    m_5_20 = fin & (abs_s > 5.0 * p999) & (abs_s <= 20.0 * p999)
    m_20_1000 = fin & (abs_s > 20.0 * p999) & (abs_s <= 1000.0 * p999)
    m_gt1000 = fin & (abs_s > 1000.0 * p999)

    print(f"\n{c:9s} | p99.9(|v|)={p999:.4e} | (5x,20x]={int(m_5_20.sum()):4d} | (20x,1000x]={int(m_20_1000.sum()):3d} | >1000x={int(m_gt1000.sum()):3d}")
    if m_5_20.sum() > 0:
        sub5 = df.loc[m_5_20, ["HARPNUM", "T_REC_TAI", c]].copy()
        sub5["nbr_med"] = med[m_5_20]
        sub5["ratio_to_nbr"] = np.abs(sub5[c]) / sub5["nbr_med"]
        sub5["ratio_to_p999"] = np.abs(sub5[c]) / p999
        print(f"  5x-20x ratio_to_nbr summary: min={sub5['ratio_to_nbr'].min():.2f}, median={sub5['ratio_to_nbr'].median():.2f}, max={sub5['ratio_to_nbr'].max():.2f}, nan_nbr={sub5['nbr_med'].isna().sum()}")
        print("  Top 5 in (5x, 20x]:")
        print(sub5.sort_values("ratio_to_p999", ascending=False).head(5).to_string(index=False))

    if m_20_1000.sum() > 0:
        sub20 = df.loc[m_20_1000, ["HARPNUM", "T_REC_TAI", c]].copy()
        sub20["nbr_med"] = med[m_20_1000]
        sub20["ratio_to_nbr"] = np.abs(sub20[c]) / sub20["nbr_med"]
        sub20["ratio_to_p999"] = np.abs(sub20[c]) / p999
        print(f"  All/Top 15 in (20x, 1000x]:")
        print(sub20.sort_values("ratio_to_p999", ascending=False).head(15).to_string(index=False))
        if m_20_1000.sum() > 15:
            print("  Bottom 10 in (20x, 1000x]:")
            print(sub20.sort_values("ratio_to_p999", ascending=True).head(10).to_string(index=False))
