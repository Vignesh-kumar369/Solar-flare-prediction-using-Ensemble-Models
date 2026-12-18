import os, glob
import pandas as pd
from sunpy.net import Fido, attrs as a

p15 = r"c:\Users\uav18\Desktop\viki\ML Course\raw_flare_data_parquet\2014-01-15.parquet"
print("2014-01-15.parquet:", pd.read_parquet(p15).dtypes.to_dict(), "rows:", len(pd.read_parquet(p15)))

# Check dtypes across 2014 flare files
dtypes_seen = set()
for f in glob.glob(r"c:\Users\uav18\Desktop\viki\ML Course\raw_flare_data_parquet\2014-*.parquet"):
    df = pd.read_parquet(f)
    dtypes_seen.add(tuple((c, str(df[c].dtype)) for c in df.columns))
print("2014 dtypes seen:", dtypes_seen)

# Test HEK GOESCls filter for M/X flares over 1 month (2015-01)
res_mx = Fido.search(
    a.Time("2015-01-01T00:00:00", "2015-02-01T00:00:00"),
    a.hek.EventType("FL"),
    a.hek.FL.GOESCls >= "M1.0",
)
print("2015-01 GOESCls >= M1.0 rows:", len(res_mx[0]) if len(res_mx) > 0 else 0)
if len(res_mx) > 0 and len(res_mx[0]) > 0:
    t = res_mx[0]
    cols = [c for c in ["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"] if c in t.colnames]
    df = t[cols].to_pandas()
    print(df["frm_name"].value_counts())
    print(df.head(10))
