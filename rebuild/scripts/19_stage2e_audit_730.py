import os
import glob
import numpy as np
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FILL_DIR = os.path.join(BASE, "rebuild", "raw_sharp_fill")
MANIFEST_PATH = os.path.join(BASE, "rebuild", "logs", "stage2e_manifest.csv")
OLD_LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")

BASE_17 = [
    "USFLUX", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "TOTUSJH",
    "TOTPOT", "MEANPOT", "TOTUSJZ", "SAVNCPP", "ABSNJZH", "AREA_ACR",
    "MEANJZH", "R_VALUE", "LAT_FWT", "MEANALP", "MEANSHR",
]


def tai_series_to_utc(t_rec_series: pd.Series) -> pd.Series:
    u = t_rec_series.astype(str).unique()
    iso = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u]
    utc_s = pd.to_datetime(Time(iso, format="isot", scale="tai").utc.isot, format="ISO8601")
    return t_rec_series.astype(str).map(dict(zip(u, utc_s)))


def main():
    man = pd.read_csv(MANIFEST_PATH)
    fill_files = sorted(glob.glob(os.path.join(FILL_DIR, "*.parquet")))
    print(f"=== 1. RAW_SHARP_FILL 730-DAY SUMMARY ===")
    print(f"Manifest rows: {len(man)}, parquet files in raw_sharp_fill: {len(fill_files)}")
    print(f"Days failing validation: {int((~man['validation_passed']).sum())}")
    print(f"Days with download_failed: {int((man['status']=='download_failed').sum())}")
    print(f"Days with zero rows in manifest: {int((man['rows']==0).sum())}")

    dfs = []
    for f in fill_files:
        df_day = pd.read_parquet(f)
        if len(df_day) > 0:
            df_day["_src_file"] = os.path.basename(f)
            dfs.append(df_day)
    raw = pd.concat(dfs, ignore_index=True)
    raw["HARPNUM"] = pd.to_numeric(raw["HARPNUM"]).astype("int64")
    raw["T_REC_TAI"] = raw["T_REC"].astype(str)
    raw["T_REC_UTC"] = tai_series_to_utc(raw["T_REC_TAI"])

    # Cross-file duplicate check
    n_total_raw = len(raw)
    dup_rows_extra = int(raw.duplicated(subset=["HARPNUM", "T_REC_TAI"]).sum())
    n_unique_keys = int(len(raw.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"])))
    print(f"\nTotal rows across all files in raw_sharp_fill: {n_total_raw}")
    print(f"Duplicate (HARPNUM, T_REC) rows across files: {dup_rows_extra}")
    print(f"Unique (HARPNUM, T_REC) rows: {n_unique_keys}")
    print(f"Unique HARPNUMs in raw_sharp_fill: {raw['HARPNUM'].nunique()}")

    if dup_rows_extra > 0:
        check_cols = BASE_17 + [c for c in ("NOAA_AR", "NOAA_ARS") if c in raw.columns]
        dedup_all = raw.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"] + check_cols)
        n_diff = len(dedup_all) - n_unique_keys
        print(f"Duplicated keys with differing features/ARs: {n_diff}")
    else:
        print("Duplicated keys with differing features: 0 (no duplicate keys across files)")

    dedup = raw.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"]).copy()
    dedup["month"] = dedup["T_REC_UTC"].dt.to_period("M").astype(str)

    # Compare against current labeled_dataset.parquet
    old = pd.read_parquet(OLD_LABELED_PATH, columns=["T_REC", "T_REC_TAI", "HARPNUM", "NOAA_AR"])
    old["month"] = old["T_REC"].dt.to_period("M").astype(str)

    print(f"\n=== 2. OVERALL COMPARISON VS labeled_dataset.parquet ===")
    print(f"Old labeled_dataset.parquet: rows={len(old)}, unique HARPNUMs={old['HARPNUM'].nunique()}")
    print(f"New raw_sharp_fill (dedup):  rows={len(dedup)}, unique HARPNUMs={dedup['HARPNUM'].nunique()}")
    print(f"Net gain: +{len(dedup) - len(old)} rows (+{100.0*(len(dedup)-len(old))/len(old):.2f}%), "
          f"+{dedup['HARPNUM'].nunique() - old['HARPNUM'].nunique()} unique HARPNUMs")

    m_new = dedup.groupby("month").agg(new_rows=("HARPNUM", "size"), new_harps=("HARPNUM", "nunique"))
    m_old = old.groupby("month").agg(old_rows=("HARPNUM", "size"), old_harps=("HARPNUM", "nunique"))
    comp = m_old.join(m_new, how="outer").fillna(0).astype(int)
    comp["row_diff"] = comp["new_rows"] - comp["old_rows"]
    comp["harp_diff"] = comp["new_harps"] - comp["old_harps"]
    print("\n=== 3. PER-MONTH COMPARISON (UTC) ===")
    print(comp.to_string())

    # New HARPs not in old labeled_dataset.parquet
    old_harps = set(old["HARPNUM"].unique())
    new_harps = set(dedup["HARPNUM"].unique())
    only_new_harps = sorted(new_harps - old_harps)
    only_old_harps = sorted(old_harps - new_harps)
    print(f"\n=== 4. NEW HARPs IN raw_sharp_fill NOT IN OLD DATA ===")
    print(f"HARPs in raw_sharp_fill but NOT in old data: {len(only_new_harps)}")
    print(f"HARPs in old data but NOT in raw_sharp_fill: {len(only_old_harps)}")

    sub_new = dedup[dedup["HARPNUM"].isin(only_new_harps)].copy()
    sub_new["NOAA_AR_num"] = pd.to_numeric(sub_new["NOAA_AR"], errors="coerce").fillna(0).astype(int)
    sub_new["NOAA_ARS_str"] = sub_new["NOAA_ARS"].astype(str).str.strip()
    sub_new["has_nonempty_noaa_ars"] = ~sub_new["NOAA_ARS_str"].isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])
    sub_new["has_nonzero_noaa_ar"] = sub_new["NOAA_AR_num"] > 0

    harp_summary = sub_new.groupby("HARPNUM").agg(
        rows=("T_REC_TAI", "size"),
        min_utc=("T_REC_UTC", "min"),
        max_utc=("T_REC_UTC", "max"),
        has_noaa_ars=("has_nonempty_noaa_ars", "any"),
        has_noaa_ar=("has_nonzero_noaa_ar", "any"),
        noaa_ars_vals=("NOAA_ARS_str", lambda s: sorted({v for v in s if v not in ("", "MISSING", "NONE", "None", "nan", "NaN", "0")})),
        noaa_ar_vals=("NOAA_AR_num", lambda s: sorted({int(v) for v in s if v > 0})),
    )
    print(f"New HARPs with non-empty NOAA_ARS: {int(harp_summary['has_noaa_ars'].sum())} / {len(only_new_harps)}")
    print(f"New HARPs with non-zero  NOAA_AR:  {int(harp_summary['has_noaa_ar'].sum())} / {len(only_new_harps)}")
    print(f"New HARPs with EITHER:             {int((harp_summary['has_noaa_ars'] | harp_summary['has_noaa_ar']).sum())} / {len(only_new_harps)}")
    print("\nList of new HARPs:")
    print(harp_summary.to_string())


if __name__ == "__main__":
    main()
