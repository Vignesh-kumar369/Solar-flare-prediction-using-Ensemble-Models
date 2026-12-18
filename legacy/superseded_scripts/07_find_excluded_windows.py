import os
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")

df = pd.read_parquet(LABELED_PATH, columns=["T_REC", "HARPNUM", "NOAA_AR", "flare", "classification"])
hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"]).astype("int64")
hm_exp = hm.assign(NOAA_AR_MAPPED=hm["NOAA_ARS"].str.split(",")).explode("NOAA_AR_MAPPED")
hm_exp["NOAA_AR_MAPPED"] = pd.to_numeric(hm_exp["NOAA_AR_MAPPED"], errors="coerce").dropna().astype("int64")
hm_exp = hm_exp[hm_exp["NOAA_AR_MAPPED"] > 0][["HARPNUM", "NOAA_AR_MAPPED"]].drop_duplicates()

jsoc_harps = set(hm_exp["HARPNUM"].unique())
jsoc_pairs = set(zip(hm_exp["HARPNUM"], hm_exp["NOAA_AR_MAPPED"]))

sharp_pos_ar = df[df["NOAA_AR"] > 0][["HARPNUM", "NOAA_AR"]].drop_duplicates()
sharp_pairs = set(zip(sharp_pos_ar["HARPNUM"], sharp_pos_ar["NOAA_AR"]))
extra_pairs = sharp_pairs - jsoc_pairs
print(f"Extra (HARPNUM, NOAA_AR) pairs in SHARP NOAA_AR column not in JSOC file (whole 2014-2015): {len(extra_pairs)}")
if extra_pairs:
    print("Extra pairs:", sorted(extra_pairs)[:20])

# Identify exact boundaries of the Aug-Oct 2014 JSOC mapping blackout
df["has_jsoc_map"] = df["HARPNUM"].isin(jsoc_harps)
df["has_sharp_ar"] = df["NOAA_AR"] > 0
df["has_any_ar"] = df["has_jsoc_map"] | df["has_sharp_ar"]

aug_oct = df[(df["T_REC"] >= "2014-08-01") & (df["T_REC"] <= "2014-10-10")].copy()
aug_oct["date_utc"] = aug_oct["T_REC"].dt.strftime("%Y-%m-%d")
by_day = aug_oct.groupby("date_utc").agg(
    total_rows=("HARPNUM", "size"),
    mapped_rows=("has_any_ar", "sum"),
    unique_harps=("HARPNUM", "nunique"),
    mapped_harps=("HARPNUM", lambda s: s[aug_oct.loc[s.index, "has_any_ar"]].nunique()),
)
print("\n=== DAILY MAPPED vs UNMAPPED SHARP ROWS (2014-08-01 to 2014-10-10 UTC) ===")
print(by_day.to_string())

# Exact timestamp of last mapped row before blackout and first mapped row after blackout
pre = aug_oct[(aug_oct["T_REC"] < "2014-09-01") & aug_oct["has_any_ar"]]
post = aug_oct[(aug_oct["T_REC"] >= "2014-09-01") & aug_oct["has_any_ar"]]
print(f"\nLast mapped SHARP row before blackout: {pre['T_REC'].max()} (HARPNUMs={sorted(pre.loc[pre['T_REC']==pre['T_REC'].max(), 'HARPNUM'].unique())})")
print(f"First mapped SHARP row after blackout: {post['T_REC'].min()} (HARPNUMs={sorted(post.loc[post['T_REC']==post['T_REC'].min(), 'HARPNUM'].unique())})")

# Check if there are ANY OTHER >=2-day periods in 2014-2015 where 0 rows have has_any_ar
df["date_utc"] = df["T_REC"].dt.strftime("%Y-%m-%d")
all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d")
full_by_day = df.groupby("date_utc").agg(total_rows=("HARPNUM", "size"), mapped_rows=("has_any_ar", "sum")).reindex(all_days, fill_value=0)
unmapped_days = full_by_day[full_by_day["mapped_rows"] == 0]
print(f"\nALL days in 2014-2015 with 0 mapped SHARP rows ({len(unmapped_days)} days):")
print(unmapped_days.to_string())
