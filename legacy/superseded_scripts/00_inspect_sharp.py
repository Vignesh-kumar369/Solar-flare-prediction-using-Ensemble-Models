import os
import glob
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")

files_2014 = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")))
files_2015 = sorted(glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
all_files = files_2014 + files_2015

expected_dates = set(pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d"))
present_dates = {os.path.basename(f).replace(".parquet", "") for f in all_files}
missing_dates = sorted(expected_dates - present_dates)
print(f"SHARP 2014 files: {len(files_2014)}, 2015 files: {len(files_2015)}, missing dates: {missing_dates}")

dfs = [pd.read_parquet(f) for f in all_files if os.path.getsize(f) > 0]
sharp = pd.concat(dfs, ignore_index=True)
print(f"Total raw rows (2014-2015): {len(sharp)}")
print("Columns:", list(sharp.columns))
print("Null counts:\n", sharp.isna().sum())
print("Duplicate (HARPNUM, T_REC) count:", sharp.duplicated(subset=["HARPNUM", "T_REC"]).sum())
print("Unique HARPNUM:", sharp["HARPNUM"].nunique())
print("T_REC sample min/max (string):", sharp["T_REC"].min(), sharp["T_REC"].max())
