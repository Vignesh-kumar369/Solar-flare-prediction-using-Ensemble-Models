import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from astropy.utils.data import conf as astropy_conf
from sunpy.net import Fido, attrs as a

astropy_conf.remote_timeout = 90.0

RAW_2015_DIR = r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\raw_flare_2015"

# 1. Load our downloaded SWPC 2015-01-01..2016-01-02 M/X flares
files = sorted(glob.glob(os.path.join(RAW_2015_DIR, "*.parquet")))
swpc_all = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
swpc_all["event_starttime"] = pd.to_datetime(swpc_all["event_starttime"])
swpc_all["ar_noaanum"] = pd.to_numeric(swpc_all["ar_noaanum"], errors="coerce").fillna(0).astype(int)
swpc_all = swpc_all.drop_duplicates(subset=["event_starttime", "fl_goescls", "ar_noaanum"]).copy()
# Restrict to target window [2015-01-01, 2016-01-03)
swpc_all = swpc_all[(swpc_all["event_starttime"] >= "2015-01-01") & (swpc_all["event_starttime"] < "2016-01-03")].copy()
swpc_all["class_letter"] = swpc_all["fl_goescls"].astype(str).str[0].str.upper()
swpc_mx = swpc_all[swpc_all["class_letter"].isin(["M", "X"])].sort_values("event_starttime").reset_index(drop=True)
print(f"Downloaded SWPC deduplicated M/X flares (2015-01-01 to 2016-01-02): {len(swpc_mx)} "
      f"(M={(swpc_mx['class_letter']=='M').sum()}, X={(swpc_mx['class_letter']=='X').sum()})", flush=True)

# 2. Query HEK (all FRMs) for M/X flares in monthly chunks
chunks = [
    ("2015-01-01T00:00:00", "2015-02-01T00:00:00"),
    ("2015-02-01T00:00:00", "2015-03-01T00:00:00"),
    ("2015-03-01T00:00:00", "2015-04-01T00:00:00"),
    ("2015-04-01T00:00:00", "2015-05-01T00:00:00"),
    ("2015-05-01T00:00:00", "2015-06-01T00:00:00"),
    ("2015-06-01T00:00:00", "2015-07-01T00:00:00"),
    ("2015-07-01T00:00:00", "2015-08-01T00:00:00"),
    ("2015-08-01T00:00:00", "2015-09-01T00:00:00"),
    ("2015-09-01T00:00:00", "2015-10-01T00:00:00"),
    ("2015-10-01T00:00:00", "2015-11-01T00:00:00"),
    ("2015-11-01T00:00:00", "2015-12-01T00:00:00"),
    ("2015-12-01T00:00:00", "2016-01-03T00:00:00"),
]


def fetch_mx_chunk(c):
    s, e = c
    for attempt in range(3):
        try:
            r = Fido.search(a.Time(s, e), a.hek.EventType("FL"), a.hek.FL.GOESCls >= "M1.0")
            if r and len(r[0]) > 0:
                t = r[0]
                cols = [col for col in ["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"] if col in t.colnames]
                df = t[cols].to_pandas()
                return c, df, None
            return c, pd.DataFrame(columns=["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"]), None
        except Exception as ex:
            err = str(ex)
            if attempt < 2:
                time.sleep((attempt + 1) * 5)
    return c, None, err


hek_dfs = []
with ThreadPoolExecutor(max_workers=4) as ex:
    for c, df, err in ex.map(fetch_mx_chunk, chunks):
        if err:
            raise RuntimeError(f"Chunk {c} failed: {err}")
        print(f"Fetched HEK M/X chunk {c[0][:10]}..{c[1][:10]}: {len(df)} rows", flush=True)
        hek_dfs.append(df)

hek_all = pd.concat(hek_dfs, ignore_index=True)
hek_all["event_starttime"] = pd.to_datetime(hek_all["event_starttime"], errors="coerce")
hek_all["class_letter"] = hek_all["fl_goescls"].astype(str).str[0].str.upper()
hek_all = hek_all[(hek_all["event_starttime"] >= "2015-01-01") & (hek_all["event_starttime"] < "2016-01-03")].copy()
hek_all = hek_all[hek_all["class_letter"].isin(["M", "X"])].copy()

print("\nHEK M/X frm_name distribution:")
print(hek_all["frm_name"].value_counts())

# Independent source: non-SWPC HEK M/X events (primarily SSW Latest Events)
indep = hek_all[hek_all["frm_name"] != "SWPC"].drop_duplicates(subset=["event_starttime", "fl_goescls"]).sort_values("event_starttime").reset_index(drop=True)
print(f"\nIndependent non-SWPC HEK unique (event_starttime, fl_goescls) M/X events: {len(indep)}")

# Match SWPC vs Independent within +-10 minutes and same class letter (or exact starttime+class)
tol = pd.Timedelta(minutes=10)

swpc_only = []
for _, row in swpc_mx.iterrows():
    m = indep[(indep["class_letter"] == row["class_letter"]) & ((indep["event_starttime"] - row["event_starttime"]).abs() <= tol)]
    if m.empty:
        swpc_only.append(row)

indep_only = []
for _, row in indep.iterrows():
    m = swpc_mx[(swpc_mx["class_letter"] == row["class_letter"]) & ((swpc_mx["event_starttime"] - row["event_starttime"]).abs() <= tol)]
    if m.empty:
        indep_only.append(row)

print(f"\n=== CROSS-CHECK RESULTS (SWPC vs Non-SWPC HEK, +-10 min & same M/X class) ===")
print(f"SWPC M/X total: {len(swpc_mx)}")
print(f"Non-SWPC HEK M/X total (unique time+class): {len(indep)}")
print(f"In SWPC but NOT in non-SWPC HEK: {len(swpc_only)}")
if swpc_only:
    print(pd.DataFrame(swpc_only)[["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))

print(f"\nIn non-SWPC HEK but NOT in SWPC: {len(indep_only)}")
if indep_only:
    print(pd.DataFrame(indep_only)[["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"]].to_string(index=False))
