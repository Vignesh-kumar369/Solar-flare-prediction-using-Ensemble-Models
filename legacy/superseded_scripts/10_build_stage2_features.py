import os
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
EXCLUDED_CSV = os.path.join(BASE, "rebuild", "reference", "excluded_windows.csv")
FLARES_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")
OUT_PATH = os.path.join(BASE, "rebuild", "features_dataset.parquet")

# 1. Load exact 55 feature names from clean_leakfree_comparison_bundle.joblib
bundle = joblib.load(BUNDLE_PATH)
FEATURES_55 = list(bundle["features"])
assert len(FEATURES_55) == 55, f"Expected 55 features, got {len(FEATURES_55)}"

BASE_FEATURES = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]
RATIO_FEATURES = ["HELICITY_per_FLUX", "VERT_CURRENT_per_FLUX"]
DELTA_SOURCES = [f for f in BASE_FEATURES if f != "LAT_FWT"] + RATIO_FEATURES
D6H_FEATURES = [f"{c}_d6h" for c in DELTA_SOURCES]
D12H_FEATURES = [f"{c}_d12h" for c in DELTA_SOURCES]

assert set(BASE_FEATURES + RATIO_FEATURES + D6H_FEATURES + D12H_FEATURES) == set(FEATURES_55)
print(f"Feature classification: base={len(BASE_FEATURES)}, ratio={len(RATIO_FEATURES)}, "
      f"d6h={len(D6H_FEATURES)}, d12h={len(D12H_FEATURES)}, total={len(FEATURES_55)}")

# 2. Load labeled_dataset.parquet (read-only)
df = pd.read_parquet(LABELED_PATH)
n_labeled = len(df)
pos_labeled = int(df["flare"].sum())
harps_labeled = int(df["HARPNUM"].nunique())
flare_harps_labeled = int(df.loc[df["flare"] == 1, "HARPNUM"].nunique())

df["T_REC_TAI_dt"] = pd.to_datetime(df["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
df = df.sort_values(["T_REC_TAI_dt", "HARPNUM"]).reset_index(drop=True)

# 3. Ratio features (exact definition verified from intermediate_deltas_ratios.parquet)
usflux_nz = df["USFLUX"].where(df["USFLUX"] != 0, np.nan)
df["HELICITY_per_FLUX"] = df["TOTUSJH"] / usflux_nz
df["VERT_CURRENT_per_FLUX"] = df["TOTUSJZ"] / usflux_nz

# 4. Time-based backward merge_asof deltas (6h and 12h, tolerance = 6 minutes)
tol = pd.Timedelta(minutes=6)
ref_cols = ["HARPNUM", "T_REC_TAI_dt"] + DELTA_SOURCES
right = df[ref_cols].copy()

df["_target_6h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=6)
df["_target_12h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=12)

# Global sort by target key (constant shift of T_REC_TAI_dt, already sorted, assert monotonic)
assert df["_target_6h"].is_monotonic_increasing
assert df["_target_12h"].is_monotonic_increasing
assert right["T_REC_TAI_dt"].is_monotonic_increasing

m6 = pd.merge_asof(
    df[["HARPNUM", "_target_6h"]],
    right.rename(columns={"T_REC_TAI_dt": "_matched_6h_tai", **{c: f"{c}__p6" for c in DELTA_SOURCES}}),
    left_on="_target_6h",
    right_on="_matched_6h_tai",
    by="HARPNUM",
    direction="backward",
    tolerance=tol,
    allow_exact_matches=True,
)
m12 = pd.merge_asof(
    df[["HARPNUM", "_target_12h"]],
    right.rename(columns={"T_REC_TAI_dt": "_matched_12h_tai", **{c: f"{c}__p12" for c in DELTA_SOURCES}}),
    left_on="_target_12h",
    right_on="_matched_12h_tai",
    by="HARPNUM",
    direction="backward",
    tolerance=tol,
    allow_exact_matches=True,
)

for c in DELTA_SOURCES:
    df[f"{c}_d6h"] = df[c] - m6[f"{c}__p6"]
    df[f"{c}_d12h"] = df[c] - m12[f"{c}__p12"]

df["_matched_6h_tai"] = m6["_matched_6h_tai"]
df["_matched_12h_tai"] = m12["_matched_12h_tai"]

# 5. excluded_label_window from excluded_windows.csv (UTC T_REC)
excl_df = pd.read_csv(EXCLUDED_CSV)
excl_mask = np.zeros(len(df), dtype=bool)
for _, w in excl_df.iterrows():
    t0 = pd.Timestamp(w["start_utc"])
    t1 = pd.Timestamp(w["end_utc"])
    excl_mask |= (df["T_REC"] >= t0) & (df["T_REC"] <= t1)
df["excluded_label_window"] = excl_mask

# 6. prior_mx_flares (M/X catalog flares strictly before UTC T_REC for any AR in HARP's AR set)
flares = pd.read_parquet(FLARES_PATH)
flares["class_letter"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
fl_mx = flares[flares["class_letter"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].copy()

hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"]).astype("int64")
hm = hm.assign(NOAA_AR_MAPPED=hm["NOAA_ARS"].str.split(",")).explode("NOAA_AR_MAPPED")
hm["NOAA_AR_MAPPED"] = pd.to_numeric(hm["NOAA_AR_MAPPED"], errors="coerce")
hm = hm.dropna(subset=["NOAA_AR_MAPPED"]).copy()
hm["NOAA_AR_MAPPED"] = hm["NOAA_AR_MAPPED"].astype("int64")
hm = hm[hm["NOAA_AR_MAPPED"] > 0][["HARPNUM", "NOAA_AR_MAPPED"]].drop_duplicates()

fl_mx_harp = fl_mx.merge(hm, left_on="ar_noaanum", right_on="NOAA_AR_MAPPED", how="inner")
harp_flare_times = {
    int(h): np.sort(grp["event_starttime"].values.astype("datetime64[ns]"))
    for h, grp in fl_mx_harp.groupby("HARPNUM")
}

prior_counts = np.zeros(len(df), dtype=np.int32)
t_utc_arr = df["T_REC"].values.astype("datetime64[ns]")
for h, idx in df.groupby("HARPNUM").groups.items():
    ev_times = harp_flare_times.get(int(h))
    if ev_times is not None:
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        prior_counts[idx_arr] = np.searchsorted(ev_times, t_utc_arr[idx_arr], side="left")
df["prior_mx_flares"] = prior_counts

# 7. Task 4: Drop-reason analysis and NaN filtering across the 55 features
harp_first_tai = df.groupby("HARPNUM")["T_REC_TAI_dt"].transform("min")
any_nan_55 = df[FEATURES_55].isna().any(axis=1)
c_src_nan_T = df[BASE_FEATURES + RATIO_FEATURES].isna().any(axis=1)
c_first_12h = (df["T_REC_TAI_dt"] - harp_first_tai) < pd.Timedelta(hours=12)
c_gap_no_match = df["_matched_6h_tai"].isna() | df["_matched_12h_tai"].isna()

# Mutually exclusive hierarchical reason breakdown
r_src_T = any_nan_55 & c_src_nan_T
r_first12 = any_nan_55 & (~r_src_T) & c_first_12h
r_gap = any_nan_55 & (~r_src_T) & (~r_first12) & c_gap_no_match
r_src_lookback = any_nan_55 & (~r_src_T) & (~r_first12) & (~r_gap)

assert (r_src_T.astype(int) + r_first12.astype(int) + r_gap.astype(int) + r_src_lookback.astype(int) == any_nan_55.astype(int)).all()


def summarize_subset(name: str, sub_mask: pd.Series):
    sub_all = df[sub_mask]
    sub_drop = df[sub_mask & any_nan_55]
    sub_keep = df[sub_mask & (~any_nan_55)]
    print(f"\n=== TASK 4 SUMMARY: {name} ===")
    print(f"Before drop -> rows={len(sub_all)}, positives={int(sub_all['flare'].sum())}, "
          f"unique_harps={sub_all['HARPNUM'].nunique()}, flaring_harps={sub_all.loc[sub_all['flare']==1, 'HARPNUM'].nunique()}")
    print(f"Dropped     -> rows={len(sub_drop)}, positives_lost={int(sub_drop['flare'].sum())}")
    print(f"  Drop reasons (mutually exclusive, summing to {len(sub_drop)}):")
    print(f"    1. Missing source value at T:        {int((sub_mask & r_src_T).sum())} (pos={int(df.loc[sub_mask & r_src_T, 'flare'].sum())})")
    print(f"    2. First 12h of HARP:                {int((sub_mask & r_first12).sum())} (pos={int(df.loc[sub_mask & r_first12, 'flare'].sum())})")
    print(f"    3. Data gaps (no match within 6m):   {int((sub_mask & r_gap).sum())} (pos={int(df.loc[sub_mask & r_gap, 'flare'].sum())})")
    print(f"    4. Missing source value at T-6h/12h: {int((sub_mask & r_src_lookback).sum())} (pos={int(df.loc[sub_mask & r_src_lookback, 'flare'].sum())})")
    print(f"  Non-exclusive individual flags among dropped:")
    print(f"    any_first_12h={(sub_mask & any_nan_55 & c_first_12h).sum()}, "
          f"any_gap_no_match={(sub_mask & any_nan_55 & c_gap_no_match).sum()}, "
          f"any_src_nan_T={(sub_mask & any_nan_55 & c_src_nan_T).sum()}")
    print(f"After drop  -> rows={len(sub_keep)}, positives={int(sub_keep['flare'].sum())}, "
          f"unique_harps={sub_keep['HARPNUM'].nunique()}, flaring_harps={sub_keep.loc[sub_keep['flare']==1, 'HARPNUM'].nunique()}")


summarize_subset("ALL ROWS", pd.Series(True, index=df.index))
summarize_subset("excluded_label_window == False", ~df["excluded_label_window"])
summarize_subset("excluded_label_window == True", df["excluded_label_window"])

# Save clean features dataset (sort cleanly by HARPNUM, T_REC_TAI_dt)
clean_df = df[~any_nan_55].drop(columns=["_target_6h", "_target_12h", "_matched_6h_tai", "_matched_12h_tai"]).copy()
clean_df = clean_df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

assert not clean_df[FEATURES_55].isna().any().any()
assert "prior_mx_flares" not in FEATURES_55

# Also save lookback timestamps on clean_df in a temporary scratch parquet for Task 5 & 6 verification, or recompute cleanly in Task 5
# Actually, let's save a lightweight auxiliary audit file in rebuild/logs/stage2_lookback_audit.parquet for Task 5!
audit_df = df.loc[~any_nan_55, ["HARPNUM", "T_REC_TAI_dt", "_matched_6h_tai", "_matched_12h_tai"]].copy()
audit_df.to_parquet(os.path.join(BASE, "rebuild", "logs", "stage2_lookback_audit.parquet"), index=False)

clean_df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved {OUT_PATH}: {len(clean_df)} rows x {clean_df.shape[1]} cols ({os.path.getsize(OUT_PATH)} bytes)")

# Lineage summary table
print("\n=== LINEAGE TABLE ===")
print(f"1. Labeled dataset (Stage 1):                  rows={n_labeled}, positives={pos_labeled}, unique_harps={harps_labeled}, flaring_harps={flare_harps_labeled}")
print(f"2. After 55-feature NaN drop (all rows):       rows={len(clean_df)}, positives={int(clean_df['flare'].sum())}, unique_harps={clean_df['HARPNUM'].nunique()}, flaring_harps={clean_df.loc[clean_df['flare']==1, 'HARPNUM'].nunique()}")
excl_clean = clean_df[clean_df["excluded_label_window"]]
usable_clean = clean_df[~clean_df["excluded_label_window"]]
print(f"3. Excluded label window rows (in features):   rows={len(excl_clean)}, positives={int(excl_clean['flare'].sum())}, unique_harps={excl_clean['HARPNUM'].nunique()}, flaring_harps={excl_clean.loc[excl_clean['flare']==1, 'HARPNUM'].nunique()}")
print(f"4. Usable rows (excluded_label_window==False): rows={len(usable_clean)}, positives={int(usable_clean['flare'].sum())}, unique_harps={usable_clean['HARPNUM'].nunique()}, flaring_harps={usable_clean.loc[usable_clean['flare']==1, 'HARPNUM'].nunique()}")
