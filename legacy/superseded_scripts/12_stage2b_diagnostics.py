import os
import glob
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")
EXCLUDED_CSV = os.path.join(BASE, "rebuild", "reference", "excluded_windows.csv")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_FEATURES = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]
RATIO_FEATURES = ["HELICITY_per_FLUX", "VERT_CURRENT_per_FLUX"]
DELTA_SOURCES = [f for f in BASE_FEATURES if f != "LAT_FWT"] + RATIO_FEATURES

df = pd.read_parquet(LABELED_PATH)
df["T_REC_TAI_dt"] = pd.to_datetime(df["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
df = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

# =========================================================
# 1. GAP DIAGNOSIS
# =========================================================
print("=== 1. GAP DIAGNOSIS ===")
df["prev_tai"] = df.groupby("HARPNUM")["T_REC_TAI_dt"].shift(1)
df["prev_utc"] = df.groupby("HARPNUM")["T_REC"].shift(1)
gaps = df[df["prev_tai"].notna()].copy()
gaps["dt_min"] = (gaps["T_REC_TAI_dt"] - gaps["prev_tai"]).dt.total_seconds() / 60.0

n_int = len(gaps)
b_12 = gaps["dt_min"] == 12.0
b_24 = gaps["dt_min"] == 24.0
b_36_60 = (gaps["dt_min"] > 24.0) & (gaps["dt_min"] <= 60.0)
b_1_6h = (gaps["dt_min"] > 60.0) & (gaps["dt_min"] <= 360.0)
b_gt6h = gaps["dt_min"] > 360.0
b_other = ~(b_12 | b_24 | b_36_60 | b_1_6h | b_gt6h)

print(f"Total consecutive intervals across {df['HARPNUM'].nunique()} HARPs: {n_int}")
for name, mask in [
    ("Exactly 12 min", b_12),
    ("Exactly 24 min", b_24),
    ("36-60 min (24, 60]", b_36_60),
    ("1-6 h (60, 360]", b_1_6h),
    ("Over 6 h (> 360)", b_gt6h),
    ("Other (<12 or 12<x<24)", b_other),
]:
    cnt = int(mask.sum())
    print(f"  {name:24s}: {cnt:7d} ({100.0 * cnt / n_int:6.3f}%)")

# Midnight clustering among intervals > 12 min
gt12 = gaps[gaps["dt_min"] > 12.0].copy()
def within_30m_midnight_utc(ts_series: pd.Series) -> pd.Series:
    sec = ts_series.dt.hour * 3600 + ts_series.dt.minute * 60 + ts_series.dt.second
    dist = np.minimum(sec, 86400 - sec)
    return dist <= 1800

near_start = within_30m_midnight_utc(gt12["prev_utc"])
near_end = within_30m_midnight_utc(gt12["T_REC"])
near_either = near_start | near_end
print(f"\nIntervals > 12 min: {len(gt12)}")
print(f"  Start within 30 min of 00:00 UTC: {int(near_start.sum())} ({100.0 * near_start.mean():.2f}%)")
print(f"  End   within 30 min of 00:00 UTC: {int(near_end.sum())} ({100.0 * near_end.mean():.2f}%)")
print(f"  Start OR end within 30 min of 00:00 UTC: {int(near_either.sum())} ({100.0 * near_either.mean():.2f}%)")

# Check daily-file-level clustering: how many >12m gaps span >=24h or hit days with <=20 total SHARP rows
df["utc_date"] = df["T_REC"].dt.strftime("%Y-%m-%d")
day_counts = df.groupby("utc_date").size()
low_days = set(day_counts[day_counts <= 50].index)
all_days_utc = set(pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d"))
missing_days_utc = all_days_utc - set(day_counts.index)
print(f"\nUTC days with 0 SHARP rows: {len(missing_days_utc)}; UTC days with 1..50 boundary-only rows: {len(low_days)}")

# Check records per HARP-day vs nominal 120
harp_day = df.groupby(["HARPNUM", "utc_date"]).size()
print(f"Records per HARP-day (all {len(harp_day)} HARP-days): mean={harp_day.mean():.2f}, median={harp_day.median():.1f}, p10={harp_day.quantile(0.10):.1f}, p90={harp_day.quantile(0.90):.1f}")

# Interior HARP-days (excluding first & last date of each HARP)
harp_bounds = df.groupby("HARPNUM")["utc_date"].agg(["min", "max"])
hd_df = harp_day.reset_index(name="n").merge(harp_bounds, on="HARPNUM")
interior_hd = hd_df[(hd_df["utc_date"] > hd_df["min"]) & (hd_df["utc_date"] < hd_df["max"])]
print(f"Records per interior HARP-day ({len(interior_hd)} HARP-days): mean={interior_hd['n'].mean():.2f}, median={interior_hd['n'].median():.1f}, p10={interior_hd['n'].quantile(0.10):.1f}, p90={interior_hd['n'].quantile(0.90):.1f}")

# Prove gap source vs raw_sharp_data_parquet_new
raw_files = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")) + glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
raw_df = pd.concat([pd.read_parquet(f, columns=["HARPNUM", "T_REC"]) for f in raw_files if os.path.getsize(f) > 0], ignore_index=True)
raw_unique_keys = len(raw_df.drop_duplicates(["HARPNUM", "T_REC"]))
print(f"\nGap provenance check:")
print(f"  Unique (HARPNUM, T_REC) keys in raw 2014-2015 files: {raw_unique_keys}")
print(f"  Rows in labeled_dataset.parquet:                      {len(df)}")
print(f"  Any distinct timestamps dropped by dedup or NaN-drop: {raw_unique_keys - len(df)}")
print(f"  Short gaps (24-60 min): {int((b_24 | b_36_60).sum())} ({100.0*(b_24 | b_36_60).sum()/n_int:.3f}%), "
      f"longer gaps (>60 min): {int((b_1_6h | b_gt6h).sum())} ({100.0*(b_1_6h | b_gt6h).sum()/n_int:.3f}%)")
# Break down gt12 by whether gap touches a missing/boundary-only UTC day
gt12["spans_missing_or_boundary_day"] = (
    gt12["prev_utc"].dt.strftime("%Y-%m-%d").isin(low_days | missing_days_utc) |
    gt12["T_REC"].dt.strftime("%Y-%m-%d").isin(low_days | missing_days_utc) |
    (gt12["dt_min"] >= 720.0)
)
print(f"  Intervals >12 min touching missing/boundary-only days or >=12h: {int(gt12['spans_missing_or_boundary_day'].sum())} / {len(gt12)} "
      f"({100.0 * gt12['spans_missing_or_boundary_day'].mean():.2f}%)")

# =========================================================
# 2. TOLERANCE SENSITIVITY (6, 12, 24, 36 min)
# =========================================================
print("\n=== 2. TOLERANCE SENSITIVITY ===")
work = df.sort_values(["T_REC_TAI_dt", "HARPNUM"]).reset_index(drop=True)
usflux_nz = work["USFLUX"].where(work["USFLUX"] != 0, np.nan)
work["HELICITY_per_FLUX"] = work["TOTUSJH"] / usflux_nz
work["VERT_CURRENT_per_FLUX"] = work["TOTUSJZ"] / usflux_nz

excl_df = pd.read_csv(EXCLUDED_CSV)
excl_mask = np.zeros(len(work), dtype=bool)
for _, w in excl_df.iterrows():
    excl_mask |= (work["T_REC"] >= pd.Timestamp(w["start_utc"])) & (work["T_REC"] <= pd.Timestamp(w["end_utc"]))
work["excluded_label_window"] = excl_mask

right = work[["HARPNUM", "T_REC_TAI_dt"] + DELTA_SOURCES].copy()
t6 = work["T_REC_TAI_dt"] - pd.Timedelta(hours=6)
t12 = work["T_REC_TAI_dt"] - pd.Timedelta(hours=12)
work_base_nan = work[BASE_FEATURES + RATIO_FEATURES].isna().any(axis=1)

for tol_min in [6, 12, 24, 36]:
    tol = pd.Timedelta(minutes=tol_min)
    m6 = pd.merge_asof(
        work[["HARPNUM"]].assign(_t=t6),
        right.rename(columns={"T_REC_TAI_dt": "_m6", **{c: f"{c}__p6" for c in DELTA_SOURCES}}),
        left_on="_t", right_on="_m6", by="HARPNUM", direction="backward", tolerance=tol,
    )
    m12 = pd.merge_asof(
        work[["HARPNUM"]].assign(_t=t12),
        right.rename(columns={"T_REC_TAI_dt": "_m12", **{c: f"{c}__p12" for c in DELTA_SOURCES}}),
        left_on="_t", right_on="_m12", by="HARPNUM", direction="backward", tolerance=tol,
    )
    # A row is kept iff no NaN in base/ratio at T, and no NaN in matched 6h/12h source values
    p6_nan = m6[[f"{c}__p6" for c in DELTA_SOURCES]].isna().any(axis=1)
    p12_nan = m12[[f"{c}__p12" for c in DELTA_SOURCES]].isna().any(axis=1)
    kept = (~work_base_nan) & (~p6_nan) & (~p12_nan)

    span_err_6 = (t6[kept] - m6.loc[kept, "_m6"]).dt.total_seconds() / 60.0
    span_err_12 = (t12[kept] - m12.loc[kept, "_m12"]).dt.total_seconds() / 60.0
    max_err = max(float(span_err_6.max()), float(span_err_12.max()))
    n_nonexact = int(((span_err_6 > 0) | (span_err_12 > 0)).sum())

    kept_df = work[kept]
    usable_df = kept_df[~kept_df["excluded_label_window"]]
    print(f"tol={tol_min:2d}m | rows_kept={len(kept_df):6d} ({100.0*len(kept_df)/len(work):.2f}%), "
          f"usable={len(usable_df):6d} | pos_kept={int(kept_df['flare'].sum()):5d}, "
          f"flaring_harps={kept_df.loc[kept_df['flare']==1,'HARPNUM'].nunique():2d} | "
          f"max_span_err={max_err:.1f}m, nonexact_kept_rows={n_nonexact}")

# =========================================================
# 3. IMPLAUSIBLE VALUES & EXTREME SAVNCPP INSPECTION
# =========================================================
print("\n=== 3. BASE FEATURE EXTREMES (from labeled_dataset.parquet) ===")
print(f"{'Feature':10s} | {'Min':>13s} | {'p0.1%':>13s} | {'p99.9%':>13s} | {'Max':>13s} | {'>1000*p99.9':>11s} | {'>1000*max(|p0.1|,|p99.9|)':>25s}")
for c in BASE_FEATURES:
    s = df[c].dropna()
    vmin = float(s.min())
    p001 = float(s.quantile(0.001))
    p999 = float(s.quantile(0.999))
    vmax = float(s.max())
    n_over_p999 = int((s.abs() > 1000.0 * p999).sum()) if p999 > 0 else int((s.abs() > 1000.0 * abs(p999)).sum())
    scale_sym = max(abs(p001), abs(p999))
    n_over_sym = int((s.abs() > 1000.0 * scale_sym).sum())
    print(f"{c:10s} | {vmin:13.4e} | {p001:13.4e} | {p999:13.4e} | {vmax:13.4e} | {n_over_p999:11d} | {n_over_sym:25d}")

print("\n=== TOP 20 MOST EXTREME |SAVNCPP| ROWS ===")
top20 = df.assign(_abs=df["SAVNCPP"].abs()).sort_values("_abs", ascending=False).head(20)
print(top20[["HARPNUM", "T_REC", "T_REC_TAI", "SAVNCPP", "USFLUX", "TOTUSJZ"]].to_string(index=False))

print("\n=== NEIGHBORING RECORDS FOR EXTREME SAVNCPP ROWS (> 1e15) ===")
ext_rows = top20[top20["SAVNCPP"].abs() > 1e15]
for _, er in ext_rows.iterrows():
    h = er["HARPNUM"]
    t_tai = er["T_REC_TAI_dt"]
    h_df = df[df["HARPNUM"] == h].sort_values("T_REC_TAI_dt").reset_index(drop=True)
    pos = h_df.index[h_df["T_REC_TAI_dt"] == t_tai][0]
    lo = max(0, pos - 2)
    hi = min(len(h_df), pos + 3)
    print(f"\nNeighbors of HARPNUM={h}, T_REC={er['T_REC']} (SAVNCPP={er['SAVNCPP']:.4e}):")
    print(h_df.iloc[lo:hi][["T_REC", "T_REC_TAI", "SAVNCPP", "USFLUX", "TOTUSJZ", "MEANGAM"]].to_string(index=False))
