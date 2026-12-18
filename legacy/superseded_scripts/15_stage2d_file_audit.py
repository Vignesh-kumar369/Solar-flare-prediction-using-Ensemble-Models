import os
import glob
import hashlib
import random
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")

df = pd.read_parquet(LABELED_PATH, columns=["T_REC", "HARPNUM"])
df["utc_date"] = df["T_REC"].dt.strftime("%Y-%m-%d")
day_counts = df.groupby("utc_date").size()

all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d").tolist()
zero_days = [d for d in all_days if day_counts.get(d, 0) == 0]
boundary_days = [d for d in all_days if 1 <= day_counts.get(d, 0) <= 50]
days_175 = sorted(zero_days + boundary_days)
assert "2015-01-06" in days_175, "Expected 2015-01-06 in 175 days"
print(f"Target days from 14_stage2c_partB.log + 2015-01-06: {len(days_175)} unique days "
      f"(zero_row={len(zero_days)}, boundary_only={len(boundary_days)}; 2015-01-06 is in boundary_only)")

other_555 = sorted(set(all_days) - set(days_175))
print(f"Remaining normal days: {len(other_555)} (2015-01-07 UTC rows={day_counts.get('2015-01-07', 0)})")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def tai_series_to_utc(t_rec_series: pd.Series) -> pd.Series:
    u = t_rec_series.astype(str).unique()
    iso = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u]
    utc_s = pd.to_datetime(Time(iso, format="isot", scale="tai").utc.isot, format="ISO8601")
    return t_rec_series.astype(str).map(dict(zip(u, utc_s)))


print("\n=== FILE AUDIT: 175 TARGET DAYS ===")
records_175 = []
for d in days_175:
    p = os.path.join(SHARP_DIR, f"{d}.parquet")
    kind = "zero_row" if d in zero_days else f"boundary({day_counts.get(d,0)})"
    if not os.path.exists(p):
        records_175.append({"file_date": d, "kind": kind, "exists": False, "rows": 0, "min_utc": None, "max_utc": None, "sha256": None, "utc_dates_inside": []})
        print(f"  {d} [{kind:12s}] MISSING")
        continue
    raw = pd.read_parquet(p, columns=["T_REC"])
    t_utc = tai_series_to_utc(raw["T_REC"])
    sh = sha256_file(p)
    dates_in = sorted(t_utc.dt.strftime("%Y-%m-%d").unique().tolist())
    records_175.append({
        "file_date": d, "kind": kind, "exists": True, "rows": len(raw),
        "min_utc": t_utc.min(), "max_utc": t_utc.max(), "sha256": sh, "utc_dates_inside": dates_in
    })
    print(f"  {d} [{kind:12s}] rows={len(raw):4d} | min_utc={t_utc.min()} | max_utc={t_utc.max()} | sha256={sh[:16]}... | dates={dates_in}")

r175_df = pd.DataFrame(records_175)
b_df = r175_df[r175_df["kind"].str.startswith("boundary") & r175_df["exists"]]
b_other_dates = b_df[b_df.apply(lambda r: r["file_date"] not in r["utc_dates_inside"] or len(r["utc_dates_inside"]) > 1, axis=1)]
b_no_own_date = b_df[b_df.apply(lambda r: r["file_date"] not in r["utc_dates_inside"], axis=1)]
b_all_wrong_main = b_df[b_df.apply(lambda r: any(dt != r["file_date"] for dt in r["utc_dates_inside"]), axis=1)]
print(f"\nBoundary-only files (existing={len(b_df)} of 150): files containing rows from OTHER UTC dates = {len(b_all_wrong_main)}; "
      f"files containing ZERO rows from their own filename date = {len(b_no_own_date)}")

# Also compute SHA-256 across ALL 728 2014-2015 files to find EVERY duplicate hash group touching the 175 (and overall!)
all_14_15 = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")) + glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
all_hashes = {}
for p in all_14_15:
    fn = os.path.basename(p).replace(".parquet", "")
    sh = sha256_file(p)
    all_hashes.setdefault(sh, []).append(fn)

print("\n=== HASH GROUPS WITHIN THE 175 TARGET FILES (count >= 2) ===")
h175 = r175_df.dropna(subset=["sha256"]).groupby("sha256")["file_date"].apply(list)
dup_175 = h175[h175.apply(len) >= 2].sort_values(key=lambda s: s.apply(lambda x: x[0]))
print(f"Identical-hash groups within the 175 files: {len(dup_175)} groups (covering {sum(len(x) for x in dup_175)} files)")
for sh, flist in dup_175.items():
    print(f"  {sh[:16]}... ({len(flist)} files): {flist}")

print("\n=== ALL HASH GROUPS ACROSS ALL 728 2014-2015 FILES THAT INCLUDE ANY OF THE 175 DAYS ===")
touch_groups = [(sh, sorted(flist)) for sh, flist in all_hashes.items() if len(flist) >= 2 and any(f in days_175 for f in flist)]
touch_groups.sort(key=lambda x: x[1][0])
print(f"Groups across 728 files touching >=1 of the 175 days: {len(touch_groups)} groups (covering {sum(len(x[1]) for x in touch_groups)} files)")
for sh, flist in touch_groups:
    tags = [f"{f}{'*' if f in days_175 else ''}" for f in flist]
    print(f"  {sh[:16]}... ({len(flist)} files): {tags}")

# Also count total duplicate hash groups across all 728 files
all_dup_groups = [(sh, sorted(flist)) for sh, flist in all_hashes.items() if len(flist) >= 2]
print(f"Total identical-hash groups across ALL 728 2014-2015 files: {len(all_dup_groups)} groups ({sum(len(x[1]) for x in all_dup_groups)} files)")

# =========================================================
# 30 RANDOM CONTROL FILES OUTSIDE THE 175 DAYS (seed 42)
# =========================================================
print("\n=== CONTROL CHECK: 30 RANDOM DAYS OUTSIDE THE 175 (seed=42) ===")
rng = random.Random(42)
ctrl_30 = sorted(rng.sample(other_555, 30))
print("Sampled 30 control days:", ctrl_30)

outside_count = 0
wrong_body_count = 0
for d in ctrl_30:
    p = os.path.join(SHARP_DIR, f"{d}.parquet")
    if not os.path.exists(p):
        print(f"  {d}: MISSING FILE! (labeled rows={day_counts.get(d,0)})")
        outside_count += 1
        wrong_body_count += 1
        continue
    raw = pd.read_parquet(p, columns=["T_REC"])
    t_utc = tai_series_to_utc(raw["T_REC"])
    date_vc = t_utc.dt.strftime("%Y-%m-%d").value_counts().to_dict()
    outside_rows = sum(v for k, v in date_vc.items() if k != d)
    own_rows = date_vc.get(d, 0)
    if outside_rows > 0:
        outside_count += 1
    if own_rows == 0 or outside_rows > own_rows:
        wrong_body_count += 1
    print(f"  {d}: rows={len(raw):4d} | min_utc={t_utc.min()} | max_utc={t_utc.max()} | own_date_rows={own_rows} | outside_date_rows={outside_rows} | dates={dict(sorted(date_vc.items()))}")

print(f"\nControl summary (30 days):")
print(f"  Files with ANY row outside filename UTC date: {outside_count} / 30")
print(f"  Files whose main body is NOT the filename UTC date (or missing): {wrong_body_count} / 30")
