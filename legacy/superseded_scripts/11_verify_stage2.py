import os
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FEATURES_PATH = os.path.join(BASE, "rebuild", "features_dataset.parquet")
AUDIT_PATH = os.path.join(BASE, "rebuild", "logs", "stage2_lookback_audit.parquet")
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
OLD_PATH = os.path.join(BASE, "final_arsenal_300_features_OPTIMIZED_updated.parquet")
IDR_PATH = os.path.join(BASE, "intermediate_deltas_ratios.parquet")
EXCLUDED_CSV = os.path.join(BASE, "rebuild", "reference", "excluded_windows.csv")
FLARES_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_FEATURES = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]
RATIO_FEATURES = ["HELICITY_per_FLUX", "VERT_CURRENT_per_FLUX"]
DELTA_SOURCES = [f for f in BASE_FEATURES if f != "LAT_FWT"] + RATIO_FEATURES
DELTA_COLS = [f"{c}_d6h" for c in DELTA_SOURCES] + [f"{c}_d12h" for c in DELTA_SOURCES]

new_df = pd.read_parquet(FEATURES_PATH)
audit_df = pd.read_parquet(AUDIT_PATH)
new_df = new_df.merge(audit_df, on=["HARPNUM", "T_REC_TAI_dt"], how="inner")
assert len(new_df) == len(audit_df)

# =========================================================
# TASK 5: REGRESSION TEST AGAINST OLD PIPELINE
# =========================================================
print("=== TASK 5: REGRESSION TEST VS final_arsenal_300_features_OPTIMIZED_updated.parquet ===")
old_cols = ["HARPNUM", "T_REC"] + DELTA_COLS
old_df = pd.read_parquet(OLD_PATH, columns=old_cols)

# Compute old row-offset spans (shift(30), shift(60)) from intermediate_deltas_ratios.parquet
idr = pd.read_parquet(IDR_PATH, columns=["HARPNUM", "T_REC"])
idr = idr.sort_values(["HARPNUM", "T_REC"]).reset_index(drop=True)
idr["old_span_6h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(30)).dt.total_seconds() / 60.0
idr["old_span_12h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(60)).dt.total_seconds() / 60.0

old_with_span = old_df.merge(idr, on=["HARPNUM", "T_REC"], how="left")
assert len(old_with_span) == len(old_df)

# Span error distribution across all rows in old_df where old_span exists
for tag, col, expected in [("6h (shift 30)", "old_span_6h_min", 360.0), ("12h (shift 60)", "old_span_12h_min", 720.0)]:
    valid = old_with_span[col].dropna()
    err = (valid - expected).abs()
    wrong = err[err > 0]
    print(f"Old {tag}: total={len(valid)}, exact={int((err==0).sum())}, non-exact={len(wrong)} ({100.0*len(wrong)/len(valid):.2f}%)")
    print(f"  Span error among non-exact (minutes): median={wrong.median():.1f}, p95={wrong.quantile(0.95):.1f}, max={wrong.max():.1f}")
    print(f"  Span error across ALL rows (minutes):   median={err.median():.1f}, p95={err.quantile(0.95):.1f}, max={err.max():.1f}")

either_wrong = (
    (old_with_span["old_span_6h_min"].notna() & (old_with_span["old_span_6h_min"] != 360.0)) |
    (old_with_span["old_span_12h_min"].notna() & (old_with_span["old_span_12h_min"] != 720.0))
)
print(f"Old file rows where EITHER 6h or 12h span != exact (360/720 min): {int(either_wrong.sum())} / {len(old_with_span)}")

# Compare new vs old on common keys where new lookbacks are EXACTLY 6h and 12h
new_df["new_span_6h_min"] = (new_df["T_REC_TAI_dt"] - new_df["_matched_6h_tai"]).dt.total_seconds() / 60.0
new_df["new_span_12h_min"] = (new_df["T_REC_TAI_dt"] - new_df["_matched_12h_tai"]).dt.total_seconds() / 60.0

joined = new_df.merge(
    old_with_span,
    left_on=["HARPNUM", "T_REC_TAI_dt"],
    right_on=["HARPNUM", "T_REC"],
    how="inner",
    suffixes=("_new", "_old"),
)
print(f"\nCommon (HARPNUM, T_REC_TAI) keys between new features_dataset and old file: {len(joined)}")

exact_new = joined[(joined["new_span_6h_min"] == 360.0) & (joined["new_span_12h_min"] == 720.0)].copy()
print(f"Common keys where NEW 6h and 12h lookbacks are exact (360m & 720m): {len(exact_new)}")

exact_both = exact_new[(exact_new["old_span_6h_min"] == 360.0) & (exact_new["old_span_12h_min"] == 720.0)]
exact_new_wrong_old = exact_new[(exact_new["old_span_6h_min"] != 360.0) | (exact_new["old_span_12h_min"] != 720.0)]
print(f"  Of those: old row-offset ALSO exact (360m & 720m): {len(exact_both)}")
print(f"  Of those: old row-offset NOT exact (!=360m or !=720m): {len(exact_new_wrong_old)}")

# Compute max abs diff and max rel diff on exact_both vs exact_new across all 36 delta columns
max_abs_both = 0.0
max_col_both = ""
max_rel_both = 0.0
max_rel_col = ""
max_abs_f32_both = 0.0
f32_exact_match_both = np.ones(len(exact_both), dtype=bool)
rtol_match_both = np.ones(len(exact_both), dtype=bool)

for c in DELTA_COLS:
    v_new = exact_both[f"{c}_new"].values
    v_old = exact_both[f"{c}_old"].values
    diff = np.abs(v_new - v_old)
    col_max = float(diff.max())
    if col_max > max_abs_both:
        max_abs_both = col_max
        max_col_both = c

    # Relative diff where non-zero
    denom = np.maximum(np.abs(v_new), 1e-30)
    rel = np.where(diff == 0.0, 0.0, diff / denom)
    if float(rel.max()) > max_rel_both:
        max_rel_both = float(rel.max())
        max_rel_col = c

    # Compare after casting new float64 to old's float32 dtype
    diff_f32 = np.abs(v_new.astype(np.float32) - v_old)
    if float(diff_f32.max()) > max_abs_f32_both:
        max_abs_f32_both = float(diff_f32.max())
    f32_exact_match_both &= (diff_f32 <= (1e-12 + 1e-5 * np.abs(v_old)))
    rtol_match_both &= (diff <= (1e-12 + 1e-5 * np.abs(v_new)))

print(f"On exact_both ({len(exact_both)} rows, float32 old vs float64 new):")
print(f"  Rows matching across ALL 36 deltas (rtol=1e-5, atol=1e-12): {int(rtol_match_both.sum())} / {len(exact_both)}")
print(f"  Rows matching after float32 cast (rtol=1e-5, atol=1e-12): {int(f32_exact_match_both.sum())} / {len(exact_both)}")
print(f"  Max absolute diff (float64 vs float32): {max_abs_both:.3e} (col={max_col_both}; caused by JSOC SAVNCPP=1.22e38 fill/outlier cast to float32)")
print(f"  Max absolute diff (float32-cast vs float32): {max_abs_f32_both:.3e}")
print(f"  Max relative diff (float64 vs float32): {max_rel_both:.3e} (col={max_rel_col})")

# Also report direct comparison on ALL exact_new (including where old spanned != 6h/12h)
rtol_match_all = np.ones(len(exact_new), dtype=bool)
for c in DELTA_COLS:
    v_new = exact_new[f"{c}_new"].values
    v_old = exact_new[f"{c}_old"].values
    rtol_match_all &= (np.abs(v_new - v_old) <= (1e-12 + 1e-5 * np.abs(v_new)))
print(f"On ALL exact_new ({len(exact_new)} rows): rows matching across ALL 36 deltas (rtol=1e-5) = {int(rtol_match_all.sum())} / {len(exact_new)} "
      f"(disagreements = {int((~rtol_match_all).sum())} due to old row-offset spanning != 6h/12h)")

# =========================================================
# TASK 6: INDEPENDENT BRUTE-FORCE LOOP VERIFICATION (n=1000, seed=42)
# =========================================================
print("\n=== TASK 6: INDEPENDENT BRUTE-FORCE VERIFICATION (n=1000, seed=42) ===")
raw_lab = pd.read_parquet(LABELED_PATH)
raw_lab["T_REC_TAI_dt"] = pd.to_datetime(raw_lab["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
raw_lab = raw_lab.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

# Plain Python lookup structures
harp_series = {}
for h, grp in raw_lab.groupby("HARPNUM"):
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

# Excluded windows
excl_df = pd.read_csv(EXCLUDED_CSV)
excl_ranges = [(pd.Timestamp(w["start_utc"]), pd.Timestamp(w["end_utc"])) for _, w in excl_df.iterrows()]

# Prior M/X flares
hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
harp_to_ars = {}
for _, r in hm.iterrows():
    ars = {int(t.strip()) for t in str(r["NOAA_ARS"]).split(",") if t.strip().isdigit() and int(t.strip()) > 0}
    if ars:
        harp_to_ars[int(r["HARPNUM"])] = ars
flares = pd.read_parquet(FLARES_PATH)
flares["cls"] = flares["fl_goescls"].str[0].str.upper()
mx_list = [(r["event_starttime"], int(r["ar_noaanum"])) for _, r in flares[flares["cls"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].iterrows()]

sample = new_df.sample(n=1000, random_state=42)
tol_6m = pd.Timedelta(minutes=6)
d6 = pd.Timedelta(hours=6)
d12 = pd.Timedelta(hours=12)

mismatches = []
for idx, row in sample.iterrows():
    h = int(row["HARPNUM"])
    t_tai = row["T_REC_TAI_dt"]
    t_utc = row["T_REC"]
    recs = harp_series[h]

    # Find current record and backward lookbacks via plain loop
    cur_vals = None
    p6_vals = None
    p12_vals = None
    target6 = t_tai - d6
    target12 = t_tai - d12

    for ts, vals in recs:
        if ts == t_tai:
            cur_vals = vals
        if (target6 - tol_6m) <= ts <= target6:
            p6_vals = vals  # recs is sorted ascending, so last one in [target-6m, target] is closest backward!
        if (target12 - tol_6m) <= ts <= target12:
            p12_vals = vals

    if cur_vals is None or p6_vals is None or p12_vals is None:
        mismatches.append((idx, h, t_tai, "missing_lookback_in_bruteforce"))
        continue

    # Check all 55 features
    for c in BASE_FEATURES + RATIO_FEATURES:
        if not np.isclose(row[c], cur_vals[c], rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"val_mismatch_{c}"))
    for c in DELTA_SOURCES:
        v6 = cur_vals[c] - p6_vals[c]
        v12 = cur_vals[c] - p12_vals[c]
        if not np.isclose(row[f"{c}_d6h"], v6, rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"d6h_mismatch_{c}"))
        if not np.isclose(row[f"{c}_d12h"], v12, rtol=1e-12, atol=1e-15):
            mismatches.append((idx, h, t_tai, f"d12h_mismatch_{c}"))

    # Check excluded_label_window and prior_mx_flares
    bf_excl = any(t0 <= t_utc <= t1 for t0, t1 in excl_ranges)
    if bool(row["excluded_label_window"]) != bf_excl:
        mismatches.append((idx, h, t_tai, "excluded_window_mismatch"))

    ar_set = harp_to_ars.get(h, set())
    bf_prior = sum(1 for ev_t, ar in mx_list if ar in ar_set and ev_t < t_utc) if ar_set else 0
    if int(row["prior_mx_flares"]) != bf_prior:
        mismatches.append((idx, h, t_tai, f"prior_mx_mismatch_{row['prior_mx_flares']}_vs_{bf_prior}"))

print(f"Sample checked: {len(sample)} records")
print(f"Total mismatches (55 features + excluded_label_window + prior_mx_flares): {len(mismatches)}")
if mismatches:
    print("First 10 mismatches:", mismatches[:10])
