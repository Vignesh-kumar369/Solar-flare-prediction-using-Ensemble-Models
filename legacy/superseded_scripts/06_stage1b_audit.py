import os
import glob
import numpy as np
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")
FLARE_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")

# ---------------------------------------------------------
# Load 2014-* and 2015-* SHARP files (and check ALL files for Task 5)
# ---------------------------------------------------------
files_2013 = sorted(glob.glob(os.path.join(SHARP_DIR, "2013-*.parquet")))
files_2014 = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")))
files_2015 = sorted(glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
files_14_15 = files_2014 + files_2015

raw_14_15 = pd.concat([pd.read_parquet(f) for f in files_14_15 if os.path.getsize(f) > 0], ignore_index=True)
raw_14_15["T_REC_TAI"] = raw_14_15["T_REC"].astype(str)
raw_14_15["HARPNUM"] = pd.to_numeric(raw_14_15["HARPNUM"], errors="raise").astype("int64")

# ---------------------------------------------------------
# TASK 5A: Verify duplicate rows removed (232,316) have identical features
# ---------------------------------------------------------
feature_cols = [c for c in raw_14_15.columns if c not in ("T_REC", "T_REC_TAI", "HARPNUM")]
dup_mask = raw_14_15.duplicated(subset=["HARPNUM", "T_REC_TAI"], keep=False)
dups = raw_14_15[dup_mask].copy()
n_removed = len(raw_14_15) - len(raw_14_15.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"]))
n_dup_keys = dups.groupby(["HARPNUM", "T_REC_TAI"]).ngroups

# Fast exact check: drop_duplicates across ALL columns (HARPNUM, T_REC_TAI, NOAA_AR, + features)
# Note: pandas drop_duplicates treats NaN == NaN as equal!
dedup_key_only = raw_14_15.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"])
dedup_all_cols = raw_14_15.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"] + feature_cols)
diff_row_count = len(dedup_all_cols) - len(dedup_key_only)

# Also explicitly count which duplicated keys differ in any column (and which columns)
diff_keys_df = dedup_all_cols[dedup_all_cols.duplicated(subset=["HARPNUM", "T_REC_TAI"], keep=False)]
n_diff_keys = diff_keys_df.groupby(["HARPNUM", "T_REC_TAI"]).ngroups if not diff_keys_df.empty else 0

print("=== TASK 5A: DUPLICATE CONSISTENCY CHECK ===")
print(f"Raw 2014-2015 rows: {len(raw_14_15)}")
print(f"Removed duplicate rows on (HARPNUM, T_REC_TAI): {n_removed}")
print(f"Unique (HARPNUM, T_REC_TAI) keys appearing >1 time: {n_dup_keys}")
print(f"Extra rows if deduplicating on (key + all features + NOAA_AR): {diff_row_count}")
print(f"Duplicated keys whose features/NOAA_AR differ: {n_diff_keys}")
if n_diff_keys > 0:
    print("Sample differing keys:\n", diff_keys_df.head(10))

# ---------------------------------------------------------
# TASK 5B: Explain 686,018 vs 686,012 difference
# ---------------------------------------------------------
dedup_14_15 = dedup_key_only.copy()
dedup_14_15["T_REC_TAI_dt"] = pd.to_datetime(dedup_14_15["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
u_tai = dedup_14_15["T_REC_TAI"].unique()
u_iso = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u_tai]
u_utc = pd.to_datetime(Time(u_iso, format="isot", scale="tai").utc.isot, format="ISO8601")
dedup_14_15["T_REC_UTC"] = dedup_14_15["T_REC_TAI"].map(dict(zip(u_tai, u_utc)))

raw_all = pd.concat([pd.read_parquet(f, columns=["T_REC", "HARPNUM"]) for f in (files_2013 + files_14_15) if os.path.getsize(f) > 0], ignore_index=True)
raw_all["T_REC_TAI"] = raw_all["T_REC"].astype(str)
dedup_all = raw_all.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"]).copy()
dedup_all["T_REC_TAI_dt"] = pd.to_datetime(dedup_all["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
u_tai_all = dedup_all["T_REC_TAI"].unique()
u_iso_all = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u_tai_all]
u_utc_all = pd.to_datetime(Time(u_iso_all, format="isot", scale="tai").utc.isot, format="ISO8601")
dedup_all["T_REC_UTC"] = dedup_all["T_REC_TAI"].map(dict(zip(u_tai_all, u_utc_all)))

c_all_tai = dedup_all[(dedup_all["T_REC_TAI_dt"] >= "2014-01-01") & (dedup_all["T_REC_TAI_dt"] < "2016-01-01")]
c_1415_tai = dedup_14_15[(dedup_14_15["T_REC_TAI_dt"] >= "2014-01-01") & (dedup_14_15["T_REC_TAI_dt"] < "2016-01-01")]
c_1415_utc = dedup_14_15[(dedup_14_15["T_REC_UTC"] >= "2014-01-01") & (dedup_14_15["T_REC_UTC"] < "2016-01-01")]

only_2013_tai = set(zip(c_all_tai["HARPNUM"], c_all_tai["T_REC_TAI"])) - set(zip(c_1415_tai["HARPNUM"], c_1415_tai["T_REC_TAI"]))
only_utc_not_tai = set(zip(c_1415_utc["HARPNUM"], c_1415_utc["T_REC_TAI"])) - set(zip(c_1415_tai["HARPNUM"], c_1415_tai["T_REC_TAI"]))

print("\n=== TASK 5B: 686,018 vs 686,012 EXPLANATION ===")
print(f"All files (2013+2014+2015), TAI in [2014-01-01, 2016-01-01): {len(c_all_tai)}")
print(f"2014+2015 files only,       TAI in [2014-01-01, 2016-01-01): {len(c_1415_tai)}")
print(f"2014+2015 files only,       UTC in [2014-01-01, 2016-01-01): {len(c_1415_utc)}")
print(f"Rows in ALL-files-TAI but NOT 2014+2015-TAI (from 2013-12-31.parquet): {len(only_2013_tai)} -> timestamps: {sorted({t for _, t in only_2013_tai})}")
print(f"Rows in 2014+2015-UTC but NOT 2014+2015-TAI (2016-01-01 00:00:00 TAI = 2015-12-31 23:59:24 UTC): {len(only_utc_not_tai)} -> timestamps: {sorted({t for _, t in only_utc_not_tai})}")

# ---------------------------------------------------------
# TASK 1: Per-day SHARP rows & unique HARPNUMs (2014-08-15 to 2014-10-10)
# ---------------------------------------------------------
print("\n=== TASK 1: PER-DAY SHARP COUNTS (2014-08-15 to 2014-10-10, UTC date) ===")
win = c_1415_utc[(c_1415_utc["T_REC_UTC"] >= "2014-08-15") & (c_1415_utc["T_REC_UTC"] < "2014-10-11")].copy()
win["date_utc"] = win["T_REC_UTC"].dt.strftime("%Y-%m-%d")
all_dates = pd.date_range("2014-08-15", "2014-10-10", freq="D").strftime("%Y-%m-%d")
daily = win.groupby("date_utc").agg(rows=("HARPNUM", "size"), unique_harps=("HARPNUM", "nunique")).reindex(all_dates, fill_value=0)
print(daily.to_string())
zero_days = daily[daily["rows"] == 0].index.tolist()
print(f"Days with zero SHARP rows (UTC) in [2014-08-15, 2014-10-10]: {zero_days}")

# Also check TAI date just to be sure
win_tai = c_1415_utc[(c_1415_utc["T_REC_TAI_dt"] >= "2014-08-15") & (c_1415_utc["T_REC_TAI_dt"] < "2014-10-11")].copy()
win_tai["date_tai"] = win_tai["T_REC_TAI_dt"].dt.strftime("%Y-%m-%d")
daily_tai = win_tai.groupby("date_tai").agg(rows=("HARPNUM", "size")).reindex(all_dates, fill_value=0)
print(f"Days with zero SHARP rows (TAI) in [2014-08-15, 2014-10-10]: {daily_tai[daily_tai['rows'] == 0].index.tolist()}")

# ---------------------------------------------------------
# TASK 2: Distinct NOAA_AR values in SHARP files in window vs JSOC map
# ---------------------------------------------------------
hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"]).astype("int64")
hm_exp = hm.assign(NOAA_AR_MAPPED=hm["NOAA_ARS"].str.split(",")).explode("NOAA_AR_MAPPED")
hm_exp["NOAA_AR_MAPPED"] = pd.to_numeric(hm_exp["NOAA_AR_MAPPED"], errors="coerce").dropna().astype("int64")
jsoc_ars = set(hm_exp["NOAA_AR_MAPPED"].unique())

distinct_sharp_ars = sorted(win["NOAA_AR"].dropna().astype("int64").unique().tolist())
print("\n=== TASK 2: DISTINCT NOAA_AR IN SHARP FILES (2014-08-15 to 2014-10-10 UTC) ===")
print(f"Total rows in window: {len(win)}, unique HARPNUMs: {win['HARPNUM'].nunique()}")
print(f"Distinct NOAA_AR values in SHARP NOAA_AR column: {distinct_sharp_ars}")
for ar in distinct_sharp_ars:
    cnt = int((win["NOAA_AR"] == ar).sum())
    harps = sorted(win.loc[win["NOAA_AR"] == ar, "HARPNUM"].unique().tolist())
    in_jsoc = (ar in jsoc_ars) if ar > 0 else False
    print(f"  NOAA_AR={ar}: rows={cnt}, in_jsoc_file={in_jsoc}, SHARP HARPNUMs={harps}")

target_range = set(range(12146, 12174))
found_in_win = target_range & set(distinct_sharp_ars)
found_anywhere = target_range & set(c_1415_utc["NOAA_AR"].dropna().astype("int64").unique())
print(f"ARs 12146..12173 in SHARP NOAA_AR column (window 2014-08-15..2014-10-10): {sorted(found_in_win)}")
print(f"ARs 12146..12173 in SHARP NOAA_AR column (entire 2014-2015 dataset): {sorted(found_anywhere)}")

# ---------------------------------------------------------
# TASK 3: List the 18 M/X flares and check [T-24h, T] SHARP rows by either mapping
# ---------------------------------------------------------
flares = pd.read_parquet(FLARE_PATH)
flares["cls"] = flares["fl_goescls"].str[0].str.upper()
mx_win = flares[(flares["cls"].isin(["M", "X"])) &
                (flares["event_starttime"] >= "2014-08-15") &
                (flares["event_starttime"] < "2014-10-11")].sort_values("event_starttime").reset_index(drop=True)

jsoc_ar_to_harps = hm_exp.groupby("NOAA_AR_MAPPED")["HARPNUM"].apply(set).to_dict()
sharp_nonzero = c_1415_utc[c_1415_utc["NOAA_AR"] > 0]
sharp_ar_to_harps = sharp_nonzero.groupby("NOAA_AR")["HARPNUM"].apply(set).to_dict()

print("\n=== TASK 3: M/X FLARES IN [2014-08-15, 2014-10-10] & SHARP COVERAGE IN [T-24h, T] ===")
print(f"Total M/X flares in [2014-08-15, 2014-10-10]: {len(mx_win)} (with ar_noaanum > 0: {(mx_win['ar_noaanum'] > 0).sum()})")
for _, fl in mx_win.iterrows():
    t_ev = fl["event_starttime"]
    ar = int(fl["ar_noaanum"])
    t_lo = t_ev - pd.Timedelta(hours=24)
    harps_jsoc = jsoc_ar_to_harps.get(ar, set()) if ar > 0 else set()
    harps_sharp_col = sharp_ar_to_harps.get(ar, set()) if ar > 0 else set()

    n_jsoc = int(((c_1415_utc["HARPNUM"].isin(harps_jsoc)) & (c_1415_utc["T_REC_UTC"] >= t_lo) & (c_1415_utc["T_REC_UTC"] <= t_ev)).sum()) if harps_jsoc else 0
    n_sharp_col = int(((c_1415_utc["NOAA_AR"] == ar) & (c_1415_utc["T_REC_UTC"] >= t_lo) & (c_1415_utc["T_REC_UTC"] <= t_ev)).sum()) if ar > 0 else 0
    n_sharp_harp = int(((c_1415_utc["HARPNUM"].isin(harps_sharp_col)) & (c_1415_utc["T_REC_UTC"] >= t_lo) & (c_1415_utc["T_REC_UTC"] <= t_ev)).sum()) if harps_sharp_col else 0
    # Also check how many SHARP rows exist AT ALL (any HARP) in [T-24h, T]
    n_any_sharp = int(((c_1415_utc["T_REC_UTC"] >= t_lo) & (c_1415_utc["T_REC_UTC"] <= t_ev)).sum())

    print(f"  {t_ev} | {fl['fl_goescls']:4s} | AR={ar:5d} | JSOC_harps={sorted(harps_jsoc)} (rows={n_jsoc}) | "
          f"SHARP_NOAA_AR_rows={n_sharp_col} (harps={sorted(harps_sharp_col)}, rows={n_sharp_harp}) | total_SHARP_rows_in_[T-24h,T]={n_any_sharp}")
