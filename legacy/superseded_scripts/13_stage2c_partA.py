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
OLD_PATH = os.path.join(BASE, "final_arsenal_300_features_OPTIMIZED_updated.parquet")
IDR_PATH = os.path.join(BASE, "intermediate_deltas_ratios.parquet")
OUT_V2_PATH = os.path.join(BASE, "rebuild", "features_dataset_v2.parquet")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_FEATURES = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]
RATIO_FEATURES = ["HELICITY_per_FLUX", "VERT_CURRENT_per_FLUX"]
DELTA_SOURCES = [f for f in BASE_FEATURES if f != "LAT_FWT"] + RATIO_FEATURES
DELTA_COLS = [f"{c}_d6h" for c in DELTA_SOURCES] + [f"{c}_d12h" for c in DELTA_SOURCES]

df = pd.read_parquet(LABELED_PATH)
df["T_REC_TAI_dt"] = pd.to_datetime(df["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
df = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

# =========================================================
# TASK 1 & 2: CUTOFF = 1000x SCALE, FLAGGING, AND 20x-1000x AUDIT
# =========================================================
print("=== TASK 1: FLAGGING NON-FINITE OR > 1000x SCALE RECORDS ===")
scales = {}
cutoffs = {}
flag_nonfin_cut = np.zeros(len(df), dtype=bool)
flag_inf_cut = np.zeros(len(df), dtype=bool)

for c in BASE_FEATURES:
    s = df[c]
    fin = s[np.isfinite(s)]
    p001 = float(fin.quantile(0.001))
    p999 = float(fin.quantile(0.999))
    sc = max(abs(p001), abs(p999))
    cut = 1000.0 * sc
    scales[c] = (p001, p999, sc, cut)
    flag_nonfin_cut |= (~np.isfinite(s)) | (s.abs() > cut)
    flag_inf_cut |= np.isinf(s) | (np.isfinite(s) & (s.abs() > cut))


def count_consecutive_runs(mask_series: pd.Series):
    # Among flagged rows, how many belong to runs of >=2 consecutive frames (12-min TAI cadence) in same HARP
    sub = df.loc[mask_series, ["HARPNUM", "T_REC_TAI_dt"]].sort_values(["HARPNUM", "T_REC_TAI_dt"]).copy()
    if sub.empty:
        return 0, 0, 0
    dt = sub.groupby("HARPNUM")["T_REC_TAI_dt"].diff().dt.total_seconds() / 60.0
    new_run = (dt != 12.0) | dt.isna()
    run_id = new_run.cumsum()
    run_sizes = sub.groupby(run_id).size()
    multi_runs = run_sizes[run_sizes >= 2]
    return int(len(run_sizes)), int(len(multi_runs)), int(multi_runs.sum())


for label, m in [
    ("Literal non-finite (~isfinite) OR |val| > 1000x", flag_nonfin_cut),
    ("Subset: +-inf OR |val| > 1000x (excluding pre-existing NaN-only)", flag_inf_cut),
]:
    n_runs, n_multi_runs, n_frames_in_multi = count_consecutive_runs(pd.Series(m, index=df.index))
    print(f"\n[{label}]")
    print(f"  Flagged rows: {int(m.sum())}, positives: {int(df.loc[m, 'flare'].sum())}, HARPs: {df.loc[m, 'HARPNUM'].nunique()}")
    print(f"  Total runs: {n_runs}, consecutive multi-frame runs (>=2 @ 12m): {n_multi_runs} (covering {n_frames_in_multi} flagged rows)")

print("\n=== TASK 2: ROWS BETWEEN 20x AND 1000x SCALE & UNFLAGGED MAX/p99.9 ===")
for c in BASE_FEATURES:
    p001, p999, sc, cut = scales[c]
    s = df[c]
    fin_mask = np.isfinite(s)
    unflagged_fin = s[fin_mask & (~flag_nonfin_cut)]
    u_p999 = float(unflagged_fin.quantile(0.999))
    u_max = float(unflagged_fin.max())
    u_min = float(unflagged_fin.min())
    ratio_p999_max = (u_max / u_p999) if u_p999 != 0 else np.nan
    ratio_sym = max(abs(u_min), abs(u_max)) / max(abs(float(unflagged_fin.quantile(0.001))), abs(u_p999))

    mid_mask = fin_mask & (s.abs() > 20.0 * sc) & (s.abs() <= 1000.0 * sc)
    n_mid = int(mid_mask.sum())
    print(f"\nFeature {c}: scale={sc:.4e}, 20x={20*sc:.4e}, 1000x={cut:.4e} | "
          f"unflagged max/p99.9={ratio_p999_max:.3f} (sym={ratio_sym:.3f}) | rows in (20x, 1000x]={n_mid}")
    if n_mid > 0:
        top10 = df.loc[mid_mask, ["HARPNUM", "T_REC", c]].assign(_a=df.loc[mid_mask, c].abs()).sort_values("_a", ascending=False).head(10)
        print(top10[["HARPNUM", "T_REC", c]].to_string(index=False))

# =========================================================
# TASK 3: SET ALL 17 BASE FEATURES TO NaN ON FLAGGED RECORDS & RERUN STAGE 2
# =========================================================
df["_is_flagged_t1"] = flag_nonfin_cut
df["_is_flagged_infcut"] = flag_inf_cut
df.loc[flag_nonfin_cut, BASE_FEATURES] = np.nan

# Sort by (T_REC_TAI_dt, HARPNUM) as in Stage 2
df = df.sort_values(["T_REC_TAI_dt", "HARPNUM"]).reset_index(drop=True)

usflux_nz = df["USFLUX"].where(df["USFLUX"] != 0, np.nan)
df["HELICITY_per_FLUX"] = df["TOTUSJH"] / usflux_nz
df["VERT_CURRENT_per_FLUX"] = df["TOTUSJZ"] / usflux_nz

tol = pd.Timedelta(minutes=6)
ref_cols = ["HARPNUM", "T_REC_TAI_dt", "_is_flagged_t1", "_is_flagged_infcut"] + DELTA_SOURCES
right = df[ref_cols].copy()

df["_target_6h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=6)
df["_target_12h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=12)

m6 = pd.merge_asof(
    df[["HARPNUM", "_target_6h"]],
    right.rename(columns={"T_REC_TAI_dt": "_matched_6h_tai",
                          "_is_flagged_t1": "_p6_flagged",
                          "_is_flagged_infcut": "_p6_infcut",
                          **{c: f"{c}__p6" for c in DELTA_SOURCES}}),
    left_on="_target_6h", right_on="_matched_6h_tai", by="HARPNUM", direction="backward", tolerance=tol, allow_exact_matches=True,
)
m12 = pd.merge_asof(
    df[["HARPNUM", "_target_12h"]],
    right.rename(columns={"T_REC_TAI_dt": "_matched_12h_tai",
                          "_is_flagged_t1": "_p12_flagged",
                          "_is_flagged_infcut": "_p12_infcut",
                          **{c: f"{c}__p12" for c in DELTA_SOURCES}}),
    left_on="_target_12h", right_on="_matched_12h_tai", by="HARPNUM", direction="backward", tolerance=tol, allow_exact_matches=True,
)

for c in DELTA_SOURCES:
    df[f"{c}_d6h"] = df[c] - m6[f"{c}__p6"]
    df[f"{c}_d12h"] = df[c] - m12[f"{c}__p12"]

df["_matched_6h_tai"] = m6["_matched_6h_tai"]
df["_matched_12h_tai"] = m12["_matched_12h_tai"]
df["_p6_flagged"] = m6["_p6_flagged"].fillna(False).astype(bool)
df["_p12_flagged"] = m12["_p12_flagged"].fillna(False).astype(bool)
df["_p6_infcut"] = m6["_p6_infcut"].fillna(False).astype(bool)
df["_p12_infcut"] = m12["_p12_infcut"].fillna(False).astype(bool)

# excluded_label_window
excl_df = pd.read_csv(EXCLUDED_CSV)
excl_mask = np.zeros(len(df), dtype=bool)
for _, w in excl_df.iterrows():
    excl_mask |= (df["T_REC"] >= pd.Timestamp(w["start_utc"])) & (df["T_REC"] <= pd.Timestamp(w["end_utc"]))
df["excluded_label_window"] = excl_mask

# prior_mx_flares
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
harp_flare_times = {int(h): np.sort(grp["event_starttime"].values.astype("datetime64[ns]")) for h, grp in fl_mx_harp.groupby("HARPNUM")}

prior_counts = np.zeros(len(df), dtype=np.int32)
t_utc_arr = df["T_REC"].values.astype("datetime64[ns]")
for h, idx in df.groupby("HARPNUM").groups.items():
    ev_times = harp_flare_times.get(int(h))
    if ev_times is not None:
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        prior_counts[idx_arr] = np.searchsorted(ev_times, t_utc_arr[idx_arr], side="left")
df["prior_mx_flares"] = prior_counts

# Drop-reason breakdown
harp_first_tai = df.groupby("HARPNUM")["T_REC_TAI_dt"].transform("min")
any_nan_55 = df[FEATURES_55].isna().any(axis=1)
c_src_nan_T = df[BASE_FEATURES + RATIO_FEATURES].isna().any(axis=1)
c_first_12h = (df["T_REC_TAI_dt"] - harp_first_tai) < pd.Timedelta(hours=12)
c_gap_no_match = df["_matched_6h_tai"].isna() | df["_matched_12h_tai"].isna()

r_src_T = any_nan_55 & c_src_nan_T
r_first12 = any_nan_55 & (~r_src_T) & c_first_12h
r_gap = any_nan_55 & (~r_src_T) & (~r_first12) & c_gap_no_match
r_src_lookback = any_nan_55 & (~r_src_T) & (~r_first12) & (~r_gap)
assert (r_src_T.astype(int) + r_first12.astype(int) + r_gap.astype(int) + r_src_lookback.astype(int) == any_nan_55.astype(int)).all()

lookback_from_flagged_all = r_src_lookback & (df["_p6_flagged"] | df["_p12_flagged"])
lookback_from_infcut = r_src_lookback & (df["_p6_infcut"] | df["_p12_infcut"])

print("\n=== TASK 4: LINEAGE & DROP REASONS (features_dataset_v2) ===")
for name, mask in [("ALL ROWS", pd.Series(True, index=df.index)), ("excluded_label_window == False", ~df["excluded_label_window"])]:
    sub_all = df[mask]
    sub_drop = df[mask & any_nan_55]
    sub_keep = df[mask & (~any_nan_55)]
    print(f"\n[{name}]")
    print(f"  Before drop -> rows={len(sub_all)}, pos={int(sub_all['flare'].sum())}, harps={sub_all['HARPNUM'].nunique()}, flaring_harps={sub_all.loc[sub_all['flare']==1,'HARPNUM'].nunique()}")
    print(f"  Dropped     -> rows={len(sub_drop)}, pos_lost={int(sub_drop['flare'].sum())}")
    print(f"    1. Missing/flagged source at T:     {int((mask & r_src_T).sum())} (pos={int(df.loc[mask & r_src_T, 'flare'].sum())})")
    print(f"    2. First 12h of HARP:               {int((mask & r_first12).sum())} (pos={int(df.loc[mask & r_first12, 'flare'].sum())})")
    print(f"    3. Data gaps (no match within 6m):  {int((mask & r_gap).sum())} (pos={int(df.loc[mask & r_gap, 'flare'].sum())})")
    print(f"    4. Lookback source was flagged:     {int((mask & lookback_from_flagged_all).sum())} (pos={int(df.loc[mask & lookback_from_flagged_all, 'flare'].sum())}; "
          f"of which from +-inf/>1000x spikes={int((mask & lookback_from_infcut).sum())})")
    print(f"    5. Other lookback source NaN:       {int((mask & r_src_lookback & (~lookback_from_flagged_all)).sum())}")
    print(f"  After drop  -> rows={len(sub_keep)}, pos={int(sub_keep['flare'].sum())}, harps={sub_keep['HARPNUM'].nunique()}, flaring_harps={sub_keep.loc[sub_keep['flare']==1,'HARPNUM'].nunique()}")

clean_v2 = df[~any_nan_55].drop(columns=[
    "_is_flagged_t1", "_is_flagged_infcut", "_target_6h", "_target_12h",
    "_matched_6h_tai", "_matched_12h_tai", "_p6_flagged", "_p12_flagged", "_p6_infcut", "_p12_infcut"
]).copy()
clean_v2 = clean_v2.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

# Assert NO inf or NaN in any of the 55 features
assert np.isfinite(clean_v2[FEATURES_55].values).all(), "Found non-finite value in 55 features of v2!"
print("\nASSERTION PASSED: 0 NaN and 0 +-inf across all 55 features in features_dataset_v2.")

print("\n=== MAX |value| / |p99.9| PER FEATURE AFTER CLEANING (features_dataset_v2) ===")
for c in FEATURES_55:
    s = clean_v2[c]
    p999_v2 = float(s.quantile(0.999))
    max_abs = float(s.abs().max())
    ratio = (max_abs / abs(p999_v2)) if p999_v2 != 0 else np.nan
    print(f"  {c:28s}: max|v|={max_abs:12.4e}, p99.9={p999_v2:12.4e}, max|v|/|p99.9|={ratio:8.2f}")

clean_v2.to_parquet(OUT_V2_PATH, index=False)
audit_v2 = df.loc[~any_nan_55, ["HARPNUM", "T_REC_TAI_dt", "_matched_6h_tai", "_matched_12h_tai"]].copy()
audit_v2.to_parquet(os.path.join(BASE, "rebuild", "logs", "stage2c_v2_lookback_audit.parquet"), index=False)
print(f"\nSaved {OUT_V2_PATH}: {len(clean_v2)} rows x {clean_v2.shape[1]} cols ({os.path.getsize(OUT_V2_PATH)} bytes)")

# =========================================================
# REGRESSION TEST VS OLD FILE (on features_dataset_v2)
# =========================================================
print("\n=== REGRESSION TEST (v2 vs old file) ===")
new_aud = clean_v2.merge(audit_v2, on=["HARPNUM", "T_REC_TAI_dt"], how="inner")
new_aud["new_span_6h_min"] = (new_aud["T_REC_TAI_dt"] - new_aud["_matched_6h_tai"]).dt.total_seconds() / 60.0
new_aud["new_span_12h_min"] = (new_aud["T_REC_TAI_dt"] - new_aud["_matched_12h_tai"]).dt.total_seconds() / 60.0

old_df = pd.read_parquet(OLD_PATH, columns=["HARPNUM", "T_REC"] + DELTA_COLS)
idr = pd.read_parquet(IDR_PATH, columns=["HARPNUM", "T_REC"]).sort_values(["HARPNUM", "T_REC"]).reset_index(drop=True)
idr["old_span_6h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(30)).dt.total_seconds() / 60.0
idr["old_span_12h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(60)).dt.total_seconds() / 60.0
old_with_span = old_df.merge(idr, on=["HARPNUM", "T_REC"], how="left")

joined = new_aud.merge(old_with_span, left_on=["HARPNUM", "T_REC_TAI_dt"], right_on=["HARPNUM", "T_REC"], how="inner", suffixes=("_new", "_old"))
exact_new = joined[(joined["new_span_6h_min"] == 360.0) & (joined["new_span_12h_min"] == 720.0)]
exact_both = exact_new[(exact_new["old_span_6h_min"] == 360.0) & (exact_new["old_span_12h_min"] == 720.0)]

max_abs_f64 = 0.0
max_abs_f32 = 0.0
max_rel_f64 = 0.0
max_col = ""
match_mask = np.ones(len(exact_both), dtype=bool)
for c in DELTA_COLS:
    vn = exact_both[f"{c}_new"].values
    vo = exact_both[f"{c}_old"].values
    d64 = np.abs(vn - vo)
    d32 = np.abs(vn.astype(np.float32) - vo)
    if float(d64.max()) > max_abs_f64:
        max_abs_f64 = float(d64.max())
        max_col = c
    max_abs_f32 = max(max_abs_f32, float(d32.max()))
    denom = np.maximum(np.abs(vn), 1e-30)
    max_rel_f64 = max(max_rel_f64, float(np.where(d64 == 0, 0.0, d64 / denom).max()))
    match_mask &= (d32 <= (1e-12 + 1e-5 * np.abs(vo)))

print(f"Common keys: {len(joined)}, exact_new: {len(exact_new)}, exact_both: {len(exact_both)}")
print(f"Matches on exact_both: {int(match_mask.sum())} / {len(exact_both)}, "
      f"max_abs(f32 cast)={max_abs_f32:.3e}, max_abs(f64 vs f32)={max_abs_f64:.3e} ({max_col}), max_rel={max_rel_f64:.3e}")

# =========================================================
# 1,000-RECORD BRUTE-FORCE CHECK (seed 42, on v2)
# =========================================================
print("\n=== 1,000-RECORD BRUTE-FORCE CHECK (v2, seed=42) ===")
harp_series = {}
for h, grp in df.groupby("HARPNUM"):
    recs = []
    for _, r in grp.iterrows():
        d = {c: float(r[c]) for c in BASE_FEATURES}
        if d["USFLUX"] != 0 and not np.isnan(d["USFLUX"]):
            d["HELICITY_per_FLUX"] = d["TOTUSJH"] / d["USFLUX"]
            d["VERT_CURRENT_per_FLUX"] = d["TOTUSJZ"] / d["USFLUX"]
        else:
            d["HELICITY_per_FLUX"] = np.nan
            d["VERT_CURRENT_per_FLUX"] = np.nan
        recs.append((r["T_REC_TAI_dt"], d))
    harp_series[int(h)] = recs

excl_ranges = [(pd.Timestamp(w["start_utc"]), pd.Timestamp(w["end_utc"])) for _, w in excl_df.iterrows()]
hm_raw = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
harp_to_ars = {
    int(r["HARPNUM"]): {int(t.strip()) for t in str(r["NOAA_ARS"]).split(",") if t.strip().isdigit() and int(t.strip()) > 0}
    for _, r in hm_raw.iterrows()
}
mx_list = [(r["event_starttime"], int(r["ar_noaanum"])) for _, r in fl_mx.iterrows()]

sample = clean_v2.sample(n=1000, random_state=42)
d6, d12, tol6 = pd.Timedelta(hours=6), pd.Timedelta(hours=12), pd.Timedelta(minutes=6)
mismatches = []
for idx, row in sample.iterrows():
    h = int(row["HARPNUM"])
    t_tai = row["T_REC_TAI_dt"]
    t_utc = row["T_REC"]
    recs = harp_series[h]
    cur_v = p6_v = p12_v = None
    t6_trg, t12_trg = t_tai - d6, t_tai - d12
    for ts, vals in recs:
        if ts == t_tai:
            cur_v = vals
        if (t6_trg - tol6) <= ts <= t6_trg:
            p6_v = vals
        if (t12_trg - tol6) <= ts <= t12_trg:
            p12_v = vals
    if cur_v is None or p6_v is None or p12_v is None:
        mismatches.append((idx, h, t_tai, "missing"))
        continue
    for c in BASE_FEATURES + RATIO_FEATURES:
        if not np.isclose(row[c], cur_v[c], rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"val_{c}"))
    for c in DELTA_SOURCES:
        if not np.isclose(row[f"{c}_d6h"], cur_v[c] - p6_v[c], rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"d6_{c}"))
        if not np.isclose(row[f"{c}_d12h"], cur_v[c] - p12_v[c], rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"d12_{c}"))
    if bool(row["excluded_label_window"]) != any(a <= t_utc <= b for a, b in excl_ranges):
        mismatches.append((idx, h, t_tai, "excl"))
    ar_set = harp_to_ars.get(h, set())
    if int(row["prior_mx_flares"]) != (sum(1 for et, ar in mx_list if ar in ar_set and et < t_utc) if ar_set else 0):
        mismatches.append((idx, h, t_tai, "prior"))

print(f"Sample checked: {len(sample)}, mismatches: {len(mismatches)}")
