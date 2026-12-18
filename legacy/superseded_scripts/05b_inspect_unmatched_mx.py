import pandas as pd

flares = pd.read_parquet(r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\combined_flares_2014_2016.parquet")
hm = pd.read_csv(r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\reference\all_harps_with_noaa_ars_2026-12-15.txt", sep=r"\s+", header=0, dtype=str)
hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"]).astype(int)
hm = hm.assign(NOAA_AR_MAPPED=hm["NOAA_ARS"].str.split(",")).explode("NOAA_AR_MAPPED")
hm["NOAA_AR_MAPPED"] = pd.to_numeric(hm["NOAA_AR_MAPPED"], errors="coerce").dropna().astype(int)
mapped_ars = set(hm["NOAA_AR_MAPPED"].unique())

flares["cls"] = flares["fl_goescls"].str[0].str.upper()
mx = flares[flares["cls"].isin(["M", "X"])].copy()
mx["in_map"] = mx["ar_noaanum"].isin(mapped_ars)

print("=== 2014-08 and 2014-09 M/X flares ===")
sub = mx[(mx["event_starttime"] >= "2014-08-01") & (mx["event_starttime"] < "2014-10-01")]
print(sub[["event_starttime", "fl_goescls", "ar_noaanum", "in_map"]].to_string(index=False))

print("\n=== ALL M/X flares with ar_noaanum > 0 and NOT in JSOC map ===")
not_in_map = mx[(mx["ar_noaanum"] > 0) & (~mx["in_map"])]
print(not_in_map[["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))

print("\n=== ALL M/X flares with ar_noaanum == 0 ===")
ar0 = mx[mx["ar_noaanum"] == 0]
print(ar0[["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))
