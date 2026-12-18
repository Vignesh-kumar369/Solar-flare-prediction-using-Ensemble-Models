import os
import glob
import pandas as pd
from sunpy.net import Fido, attrs as a

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FLARE_DIR = os.path.join(BASE, "raw_flare_data_parquet")

# 1. Inspect 2014 flare files
flare_2014 = sorted(glob.glob(os.path.join(FLARE_DIR, "2014-*.parquet")))
zero_row_files = []
dfs = []
for f in flare_2014:
    df = pd.read_parquet(f)
    if len(df) == 0:
        zero_row_files.append(os.path.basename(f))
    df["_src_file"] = os.path.basename(f)
    dfs.append(df)

all2014 = pd.concat(dfs, ignore_index=True)
print(f"2014 files: {len(flare_2014)}, zero-row files: {len(zero_row_files)} -> {zero_row_files[:10]}")
print("2014 total rows:", len(all2014))
print("2014 exact duplicates on (event_starttime, fl_goescls, ar_noaanum):",
      all2014.duplicated(subset=["event_starttime", "fl_goescls", "ar_noaanum"]).sum())
dups = all2014[all2014.duplicated(subset=["event_starttime", "fl_goescls", "ar_noaanum"], keep=False)]
if not dups.empty:
    print("Sample 2014 duplicates:\n", dups.head(10))
print("2014 ar_noaanum == 0 count:", (all2014["ar_noaanum"] == 0).sum())
print("2014 class letters:", all2014["fl_goescls"].astype(str).str[0].value_counts().to_dict())

# 2. Test Fido HEK query on 2015-01-01 to 2015-01-05
print("\n--- Testing Fido HEK SWPC vs ALL FL for 2015-01-01 to 2015-01-05 ---")
res_swpc = Fido.search(
    a.Time("2015-01-01T00:00:00", "2015-01-05T00:00:00"),
    a.hek.EventType("FL"),
    a.hek.FRM.Name == "SWPC",
)
print("SWPC len(res):", len(res_swpc), "rows:", len(res_swpc[0]) if len(res_swpc) > 0 else 0)
if len(res_swpc) > 0 and len(res_swpc[0]) > 0:
    t = res_swpc[0]
    cols = [c for c in ["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"] if c in t.colnames]
    print(t[cols].to_pandas().head(10))

res_all = Fido.search(
    a.Time("2015-01-01T00:00:00", "2015-01-05T00:00:00"),
    a.hek.EventType("FL"),
)
print("ALL FL len(res):", len(res_all), "rows:", len(res_all[0]) if len(res_all) > 0 else 0)
if len(res_all) > 0 and len(res_all[0]) > 0:
    t2 = res_all[0]
    cols2 = [c for c in ["event_starttime", "fl_goescls", "ar_noaanum", "frm_name", "obs_observatory"] if c in t2.colnames]
    df_all = t2[cols2].to_pandas()
    print("frm_name counts:\n", df_all["frm_name"].value_counts())
    mx = df_all[df_all["fl_goescls"].astype(str).str.upper().str.startswith(("M", "X"))]
    print("Sample M/X in ALL FL:\n", mx)
