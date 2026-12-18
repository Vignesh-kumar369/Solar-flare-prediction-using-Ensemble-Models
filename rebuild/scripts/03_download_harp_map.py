import os
import urllib.request
from datetime import datetime, timezone
import pandas as pd

URL = "http://jsoc.stanford.edu/doc/data/hmi/harpnum_to_noaa/all_harps_with_noaa_ars.txt"
REF_DIR = r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\reference"
os.makedirs(REF_DIR, exist_ok=True)

today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
out_path = os.path.join(REF_DIR, f"all_harps_with_noaa_ars_{today_str}.txt")

print(f"Downloading {URL} -> {out_path}")
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=60) as resp:
    data = resp.read()

with open(out_path, "wb") as f:
    f.write(data)

print(f"Downloaded {len(data)} bytes.")

# Inspect header and sample lines
text = data.decode("utf-8", errors="replace").splitlines()
print(f"Total lines: {len(text)}")
print("First 10 lines:")
for line in text[:10]:
    print(" ", line)
print("Last 5 lines:")
for line in text[-5:]:
    print(" ", line)

# Parse mapping
df = pd.read_csv(out_path, sep=r"\s+", comment="#", names=["HARPNUM", "NOAA_ARS"], dtype=str)
print(f"\nParsed rows: {len(df)}")
df["ar_list"] = df["NOAA_ARS"].fillna("").str.split(",")
multi = df[df["ar_list"].apply(lambda x: len([v for v in x if v.strip().isdigit() and int(v) > 0]) > 1)]
print(f"HARPs mapping to >1 NOAA AR: {len(multi)}")
if not multi.empty:
    print("Sample multi-AR HARPs:\n", multi[["HARPNUM", "NOAA_ARS"]].head(5))
