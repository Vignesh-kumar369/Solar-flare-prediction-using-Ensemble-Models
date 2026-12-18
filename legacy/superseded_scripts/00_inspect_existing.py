import os
import glob
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FLARE_DIR = os.path.join(BASE, "raw_flare_data_parquet")
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")

flare_files = sorted(glob.glob(os.path.join(FLARE_DIR, "*.parquet")))
print(f"raw_flare_data_parquet total parquet files: {len(flare_files)}")
print(f"First 3: {[os.path.basename(f) for f in flare_files[:3]]}")
print(f"Last 3: {[os.path.basename(f) for f in flare_files[-3:]]}")

flare_2014 = sorted(glob.glob(os.path.join(FLARE_DIR, "2014-*.parquet")))
print(f"raw_flare_data_parquet 2014-*.parquet count: {len(flare_2014)}")
empty_2014 = [os.path.basename(f) for f in flare_2014 if os.path.getsize(f) == 0]
print(f"Empty (0-byte) 2014 flare files: {len(empty_2014)} -> {empty_2014[:10]}")

sample_flare = pd.read_parquet(flare_2014[0])
print("\nSample 2014 flare schema & dtypes:")
print(sample_flare.dtypes)
print(sample_flare.head(5))

all_2014_flares = pd.concat([pd.read_parquet(f) for f in flare_2014 if os.path.getsize(f) > 0], ignore_index=True)
print(f"\nCombined 2014 flares rows: {len(all_2014_flares)}")
print("Columns:", list(all_2014_flares.columns))
print("Null counts:\n", all_2014_flares.isna().sum())
print("event_starttime dtype:", all_2014_flares["event_starttime"].dtype)
print("event_starttime min/max:", all_2014_flares["event_starttime"].min(), all_2014_flares["event_starttime"].max())

sharp_2014 = sorted(glob.glob(os.path.join(SHARP_DIR, "2014-*.parquet")))
sharp_2015 = sorted(glob.glob(os.path.join(SHARP_DIR, "2015-*.parquet")))
print(f"\nraw_sharp_data_parquet_new 2014 files: {len(sharp_2014)}, 2015 files: {len(sharp_2015)}")
sample_sharp = pd.read_parquet(sharp_2014[0])
print("Sample SHARP schema & dtypes:")
print(sample_sharp.dtypes)
print(sample_sharp[["T_REC", "HARPNUM", "NOAA_AR"]].head(5) if "NOAA_AR" in sample_sharp.columns else sample_sharp.head(5))
print("Sample 2015 SHARP T_REC:", pd.read_parquet(sharp_2015[0])[["T_REC", "HARPNUM"]].head(3))
