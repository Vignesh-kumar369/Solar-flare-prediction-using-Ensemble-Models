import os, glob
import pandas as pd

SHARP_DIR = r"c:\Users\uav18\Desktop\viki\ML Course\raw_sharp_data_parquet_new"
all_files = sorted(glob.glob(os.path.join(SHARP_DIR, "*.parquet")))
dfs = []
for f in all_files:
    if os.path.getsize(f) > 0:
        df = pd.read_parquet(f, columns=["T_REC", "HARPNUM"])
        df["_file"] = os.path.basename(f)
        dfs.append(df)

all_sharp = pd.concat(dfs, ignore_index=True)
all_sharp["T_REC_dt"] = pd.to_datetime(all_sharp["T_REC"], format="%Y.%m.%d_%H:%M:%S_TAI", errors="coerce")
print("Total rows across ALL 2013-2015 files:", len(all_sharp))
print("Null T_REC_dt:", all_sharp["T_REC_dt"].isna().sum())
dedup = all_sharp.drop_duplicates(subset=["HARPNUM", "T_REC_dt"])
print("Unique (HARPNUM, T_REC_dt) across ALL files:", len(dedup))

# Check coverage of days in 2014-01-01 to 2015-12-31
in_range = dedup[(dedup["T_REC_dt"] >= "2014-01-01") & (dedup["T_REC_dt"] < "2016-01-01")]
print("Unique (HARPNUM, T_REC_dt) with TAI in [2014-01-01, 2016-01-01):", len(in_range))
days_present = set(in_range["T_REC_dt"].dt.strftime("%Y-%m-%d").unique())
all_days = set(pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d"))
missing_days = sorted(all_days - days_present)
print(f"Days covered in [2014-01-01, 2015-12-31]: {len(days_present)} / {len(all_days)}, missing: {missing_days}")

# Compare vs loading only 2014-* and 2015-* files
sub2 = all_sharp[all_sharp["_file"].str.startswith(("2014-", "2015-"))].drop_duplicates(subset=["HARPNUM", "T_REC_dt"])
sub2_in = sub2[(sub2["T_REC_dt"] >= "2014-01-01") & (sub2["T_REC_dt"] < "2016-01-01")]
days_present_2 = set(sub2_in["T_REC_dt"].dt.strftime("%Y-%m-%d").unique())
print(f"Using ONLY 2014-* & 2015-* files: unique rows in [2014, 2016)={len(sub2_in)}, days={len(days_present_2)}, missing={sorted(all_days - days_present_2)}")
