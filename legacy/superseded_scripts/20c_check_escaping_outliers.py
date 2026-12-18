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

for c in ["TOTUSJH", "TOTUSJZ", "SAVNCPP", "ABSNJZH", "MEANJZH"]:
    s = df[c].values.astype(np.float64)
    fin = np.isfinite(s)
    p999 = float(np.quantile(np.abs(s[fin]), 0.999))
    sa = np.where(fin, np.abs(s), np.nan)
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
    has = np.any(np.isfinite(nbrs), axis=1)
    med = np.full(n, np.nan)
    med[has] = np.nanmedian(nbrs[has], axis=1)
    flag = (~fin) | (fin & has & (np.abs(s) > 20.0 * med) & (np.abs(s) > p999))
    rem = fin & (~flag) & (np.abs(s) > 20.0 * p999)
    print(f"{c}: remaining >20*p999 after single-pass neighbor test = {int(rem.sum())} (p999={p999:.4e})")
    if rem.sum() > 0:
        print(df.loc[rem, ["HARPNUM", "T_REC_TAI", c]].assign(nbr_med=med[rem]).to_string(index=False))
