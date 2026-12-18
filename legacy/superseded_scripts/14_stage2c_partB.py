import os
import glob
import random
import pandas as pd
from astropy.utils.data import conf as astropy_conf
from sunpy.net import attrs as a
from sunpy.net.jsoc import JSOCClient

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")
FLARES_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")

df = pd.read_parquet(LABELED_PATH, columns=["T_REC", "HARPNUM"])
df["utc_date"] = df["T_REC"].dt.strftime("%Y-%m-%d")
day_counts = df.groupby("utc_date").size()

all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d").tolist()
zero_days = [d for d in all_days if day_counts.get(d, 0) == 0]
boundary_days = [d for d in all_days if 1 <= day_counts.get(d, 0) <= 50]
other_min = min(day_counts.get(d, 0) for d in all_days if day_counts.get(d, 0) > 50)

print(f"=== TASK 5: ZERO-ROW ({len(zero_days)}) & BOUNDARY-ONLY ({len(boundary_days)}) UTC DAYS ===")
print(f"Min row count among remaining {len(all_days)-len(zero_days)-len(boundary_days)} days: {other_min}")
print(f"Max row count among boundary-only days: {max(day_counts.get(d, 0) for d in boundary_days)}")


def compress_ranges(dates_list):
    if not dates_list:
        return []
    ts = [pd.Timestamp(d) for d in sorted(dates_list)]
    ranges = []
    start = prev = ts[0]
    for cur in ts[1:]:
        if (cur - prev).days == 1:
            prev = cur
        else:
            ranges.append((start.strftime("%Y-%m-%d"), prev.strftime("%Y-%m-%d"), (prev - start).days + 1))
            start = prev = cur
    ranges.append((start.strftime("%Y-%m-%d"), prev.strftime("%Y-%m-%d"), (prev - start).days + 1))
    return ranges


print("\nZero-row UTC day ranges (25 days):")
for s, e, n in compress_ranges(zero_days):
    print(f"  {s} .. {e} ({n}d)" if s != e else f"  {s} (1d)")

print("\nBoundary-only UTC day ranges (150 days):")
for s, e, n in compress_ranges(boundary_days):
    print(f"  {s} .. {e} ({n}d)" if s != e else f"  {s} (1d)")

# Check raw daily file existence & size for each of the 175 days
days_175 = sorted(zero_days + boundary_days)
print(f"\nRaw file check for the {len(days_175)} days in raw_sharp_data_parquet_new:")
missing_files = []
zero_byte_175 = []
sizes_175 = []
for d in days_175:
    p = os.path.join(SHARP_DIR, f"{d}.parquet")
    exists = os.path.exists(p)
    sz = os.path.getsize(p) if exists else -1
    kind = "zero_row" if d in zero_days else f"boundary({day_counts.get(d,0)})"
    sizes_175.append((d, kind, exists, sz))
    if not exists:
        missing_files.append((d, kind))
    elif sz == 0:
        zero_byte_175.append((d, kind))

print(f"  Files missing: {len(missing_files)} -> {[x[0] for x in missing_files]}")
print(f"  Files existing with size == 0 bytes: {len(zero_byte_175)}")
ex_sizes = [x[3] for x in sizes_175 if x[2]]
print(f"  Files existing with size > 0 bytes: {len(ex_sizes)} (min={min(ex_sizes)} B, median={pd.Series(ex_sizes).median():.0f} B, max={max(ex_sizes)} B)")
print("  Full 175-day file listing:")
for d, kind, exists, sz in sizes_175:
    print(f"    {d} [{kind:13s}]: exists={exists}, size_bytes={sz}")

all_raw_parquets = sorted(glob.glob(os.path.join(SHARP_DIR, "*.parquet")))
raw_14_15_parquets = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")) + glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
print(f"\nRaw SHARP files of size 0 bytes (all {len(all_raw_parquets)} files): {sum(1 for f in all_raw_parquets if os.path.getsize(f)==0)}")
print(f"Raw SHARP files of size 0 bytes (2014-2015, {len(raw_14_15_parquets)} files): {sum(1 for f in raw_14_15_parquets if os.path.getsize(f)==0)}")
zero_row_parquets = [os.path.basename(f) for f in raw_14_15_parquets if os.path.getsize(f) > 0 and len(pd.read_parquet(f, columns=['HARPNUM'])) == 0]
print(f"Raw 2014-2015 SHARP parquet files with 0 data rows: {len(zero_row_parquets)} -> {zero_row_parquets}")

# =========================================================
# TASK 6: JSOC QUERY TEST ON 5 RANDOM DAYS FROM THE 175 (seed 42)
# =========================================================
print("\n=== TASK 6: JSOC QUERY TEST ON 5 SAMPLED DAYS (seed=42) ===")
rng = random.Random(42)
sample_5 = rng.sample(days_175, 5)
print("Sampled 5 days:", sample_5)

astropy_conf.remote_timeout = 90.0
jsoc_client = JSOCClient()
EMAIL_FOR_JSOC = "your_email@gmail.com"

for d in sample_5:
    start_str = f"{d}T00:00:00"
    end_str = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00")
    try:
        resp = jsoc_client.search(
            a.Time(start_str, end_str),
            a.jsoc.Series("hmi.sharp_720s"),
            a.jsoc.Notify(EMAIL_FOR_JSOC),
        )
        n_rows = len(resp)
        print(f"  {d} [{start_str}..{end_str}]: JSOC returned {n_rows} records")
    except Exception as e:
        print(f"  {d} [{start_str}..{end_str}]: JSOC query error/blocked: {e}")

# =========================================================
# TASK 7: M/X FLARES ON OR WITHIN 24H AFTER THE 175 DAYS
# =========================================================
print("\n=== TASK 7: M/X FLARES ON OR WITHIN 24H AFTER THE 175 DAYS ===")
flares = pd.read_parquet(FLARES_PATH)
flares["cls"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
mx = flares[flares["cls"].isin(["M", "X"])].copy()

days_175_set = set(days_175)
prev_day_in_175 = (mx["event_starttime"] - pd.Timedelta(hours=24)).dt.strftime("%Y-%m-%d").isin(days_175_set)
same_day_in_175 = mx["event_starttime"].dt.strftime("%Y-%m-%d").isin(days_175_set)

# Exact check: exists d in days_175 such that d 00:00:00 <= event_starttime <= d 23:59:59 + 24h (i.e. < (d+2) 00:00:00)
d_ts = [pd.Timestamp(d) for d in days_175]
in_on_or_24h = []
for t_ev in mx["event_starttime"]:
    hit = any(d0 <= t_ev <= (d0 + pd.Timedelta(hours=48)) for d0 in d_ts)  # d0..d0+24h is on day d; d0+24h..d0+48h is within 24h after day d
    in_on_or_24h.append(hit)

mx["on_day"] = same_day_in_175
mx["on_or_24h_after"] = in_on_or_24h

on_mx = mx[mx["on_day"]]
win_mx = mx[mx["on_or_24h_after"]]
print(f"Total M/X catalog flares (2014-2016): {len(mx)} (M={(mx['cls']=='M').sum()}, X={(mx['cls']=='X').sum()})")
print(f"M/X flares ON one of the 175 days: {len(on_mx)} (M={(on_mx['cls']=='M').sum()}, X={(on_mx['cls']=='X').sum()})")
print(f"M/X flares ON OR WITHIN 24H AFTER one of the 175 days: {len(win_mx)} (M={(win_mx['cls']=='M').sum()}, X={(win_mx['cls']=='X').sum()})")
print(f"  By year (on or within 24h after): {win_mx['event_starttime'].dt.year.value_counts().sort_index().to_dict()}")
print(f"  Of which X-class flares: {len(win_mx[win_mx['cls']=='X'])}")
if not win_mx[win_mx["cls"] == "X"].empty:
    print(win_mx[win_mx["cls"] == "X"][["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))
