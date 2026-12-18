import os
import glob
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FLARE_2014_DIR = os.path.join(BASE, "raw_flare_data_parquet")
FLARE_2015_DIR = os.path.join(BASE, "rebuild", "raw_flare_2015")
OUT_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")

files_2014 = sorted(glob.glob(os.path.join(FLARE_2014_DIR, "2014-*.parquet")))
files_2015 = sorted(glob.glob(os.path.join(FLARE_2015_DIR, "*.parquet")))

print(f"2014 daily files: {len(files_2014)}")
print(f"2015-2016 daily files: {len(files_2015)}")

dfs = []
for f in files_2014 + files_2015:
    df = pd.read_parquet(f)
    if len(df) > 0:
        dfs.append(df)

raw = pd.concat(dfs, ignore_index=True)
raw["event_starttime"] = pd.to_datetime(raw["event_starttime"], errors="coerce")
raw["fl_goescls"] = raw["fl_goescls"].astype(str).str.strip()
raw["ar_noaanum"] = pd.to_numeric(raw["ar_noaanum"], errors="coerce").fillna(0).astype("int32")

print(f"\nCombined raw rows (before deduplication): {len(raw)}")
print(f"Null event_starttime: {raw['event_starttime'].isna().sum()}")
exact_dups = raw.duplicated(subset=["event_starttime", "fl_goescls", "ar_noaanum"]).sum()
print(f"Exact duplicate rows on (event_starttime, fl_goescls, ar_noaanum): {exact_dups}")

dedup = raw.drop_duplicates(subset=["event_starttime", "fl_goescls", "ar_noaanum"]).sort_values("event_starttime").reset_index(drop=True)
print(f"Deduplicated total rows: {len(dedup)}")
print(f"Timestamp range: {dedup['event_starttime'].min()} to {dedup['event_starttime'].max()}")

# Check same-timestamp duplicates with differing class or AR
ts_dups = dedup[dedup.duplicated(subset=["event_starttime"], keep=False)]
print(f"Rows sharing exact event_starttime after exact dedup: {len(ts_dups)}")
if not ts_dups.empty:
    print(ts_dups.to_string(index=False))

dedup["year"] = dedup["event_starttime"].dt.year
dedup["month"] = dedup["event_starttime"].dt.to_period("M").astype(str)
dedup["class_letter"] = dedup["fl_goescls"].str[0].str.upper()

print("\n=== COUNTS BY YEAR AND CLASS ===")
print(pd.crosstab(dedup["year"], dedup["class_letter"], margins=True))

# Restrict summary table to 2014-01 through 2015-12 for monthly assertion
m_24 = [str(p) for p in pd.period_range("2014-01", "2015-12", freq="M")]
sub24 = dedup[dedup["month"].isin(m_24)]
ct_month = pd.crosstab(sub24["month"], sub24["class_letter"]).reindex(m_24, fill_value=0)
for cls in ["B", "C", "M", "X"]:
    if cls not in ct_month.columns:
        ct_month[cls] = 0
ct_month["Total"] = ct_month.sum(axis=1)
print("\n=== COUNTS BY MONTH (2014-01 to 2015-12) AND CLASS ===")
print(ct_month.to_string())

# Assert every month 2014-01 to 2015-12 has C-class flares
zero_c = ct_month[ct_month["C"] == 0].index.tolist()
assert len(zero_c) == 0, f"Months with zero C-class flares: {zero_c}"
print("\nASSERTION PASSED: Every month from 2014-01 to 2015-12 contains C-class flares.")

zero_m = ct_month[ct_month["M"] == 0].index.tolist()
zero_x = ct_month[ct_month["X"] == 0].index.tolist()
zero_mx = ct_month[(ct_month["M"] + ct_month["X"]) == 0].index.tolist()
print(f"Months with zero M flares: {zero_m}")
print(f"Months with zero X flares: {zero_x}")
print(f"Months with zero M or X flares (M+X == 0): {zero_mx}")

# Also note boundary rows outside 2014-01..2015-12
outside = dedup[~dedup["month"].isin(m_24)]
print(f"\nBoundary flares outside 2014-01..2015-12 (kept for 24h lookahead): {len(outside)}")
if not outside.empty:
    print(outside[["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))

dedup.drop(columns=["year", "month", "class_letter"]).to_parquet(OUT_PATH, index=False)
print(f"\nSaved deduplicated combined flare catalog to {OUT_PATH}")
