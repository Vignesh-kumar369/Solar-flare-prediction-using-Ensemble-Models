import os
import glob
import numpy as np
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")
FLARE_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")
OUT_PARQUET = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")


def load_sharp_2014_2015(sharp_dir: str) -> pd.DataFrame:
    files_2014 = sorted(glob.glob(os.path.join(sharp_dir, "2014-*.parquet")))
    files_2015 = sorted(glob.glob(os.path.join(sharp_dir, "2015-*.parquet")))
    all_files = files_2014 + files_2015
    if not all_files:
        raise FileNotFoundError(f"No 2014/2015 SHARP files in {sharp_dir}")

    dfs = [pd.read_parquet(f) for f in all_files if os.path.getsize(f) > 0]
    df = pd.concat(dfs, ignore_index=True)
    raw_rows = len(df)

    # Preserve original TAI string before converting to UTC
    df["T_REC_TAI"] = df["T_REC"].astype(str)
    df["HARPNUM"] = pd.to_numeric(df["HARPNUM"], errors="raise").astype("int64")

    # Deduplicate overlapping daily file downloads on (HARPNUM, T_REC_TAI)
    df = df.sort_values(["HARPNUM", "T_REC_TAI"]).drop_duplicates(subset=["HARPNUM", "T_REC_TAI"]).reset_index(drop=True)
    dedup_rows = len(df)

    # Vectorized TAI -> UTC conversion via astropy on unique timestamps
    unique_tai = df["T_REC_TAI"].unique()
    iso_tai = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in unique_tai]
    t_astropy = Time(iso_tai, format="isot", scale="tai")
    utc_strs = t_astropy.utc.isot
    utc_series = pd.to_datetime(utc_strs, format="ISO8601")
    tai_to_utc = dict(zip(unique_tai, utc_series))
    df["T_REC"] = df["T_REC_TAI"].map(tai_to_utc)

    # Sanity-check leap second offsets on boundary dates
    tai_naive = pd.to_datetime(df["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")
    offsets_sec = (tai_naive - df["T_REC"]).dt.total_seconds()
    pre_leap = offsets_sec[df["T_REC"] < pd.Timestamp("2015-07-01")]
    post_leap = offsets_sec[df["T_REC"] >= pd.Timestamp("2015-07-01")]
    assert (pre_leap == 35.0).all(), f"Unexpected pre-leap offset: {pre_leap.unique()}"
    assert (post_leap == 36.0).all(), f"Unexpected post-leap offset: {post_leap.unique()}"

    # Filter strictly to UTC window [2014-01-01, 2016-01-01)
    before_filter = len(df)
    df = df[(df["T_REC"] >= pd.Timestamp("2014-01-01 00:00:00")) & (df["T_REC"] < pd.Timestamp("2016-01-01 00:00:00"))].copy()
    df = df.sort_values(["HARPNUM", "T_REC"]).reset_index(drop=True)

    print(f"SHARP files loaded: {len(files_2014)} (2014) + {len(files_2015)} (2015) = {len(all_files)}")
    print(f"Raw SHARP rows: {raw_rows}")
    print(f"Deduplicated (HARPNUM, T_REC_TAI) rows: {dedup_rows} (removed {raw_rows - dedup_rows} duplicates)")
    print(f"Rows in UTC [2014-01-01, 2016-01-01): {len(df)} (dropped {before_filter - len(df)} outside UTC range)")
    print(f"UTC T_REC min/max: {df['T_REC'].min()} to {df['T_REC'].max()}")
    print(f"Verified TAI-UTC offset: 35s for {len(pre_leap)} rows (<2015-07-01 UTC), 36s for {len(post_leap)} rows (>=2015-07-01 UTC)")
    any_nan_rows = df.isna().any(axis=1).sum()
    print(f"Rows with >=1 missing feature value (preserved in Stage 1): {any_nan_rows}")
    return df


def load_harp_map(path: str) -> pd.DataFrame:
    hm = pd.read_csv(path, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm = hm.assign(NOAA_AR_MAPPED=hm["NOAA_ARS"].fillna("").str.split(",")).explode("NOAA_AR_MAPPED")
    hm["NOAA_AR_MAPPED"] = pd.to_numeric(hm["NOAA_AR_MAPPED"], errors="coerce")
    hm = hm.dropna(subset=["NOAA_AR_MAPPED"]).copy()
    hm["NOAA_AR_MAPPED"] = hm["NOAA_AR_MAPPED"].astype("int64")
    hm = hm[hm["NOAA_AR_MAPPED"] > 0][["HARPNUM", "NOAA_AR_MAPPED"]].drop_duplicates().reset_index(drop=True)
    return hm


def label_vectorized(sharp_df: pd.DataFrame, flares_df: pd.DataFrame, harp_map: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sharp_df = sharp_df.copy()
    sharp_df["classification"] = "Non-flare"
    sharp_df["flare"] = np.int8(0)

    rank_map = {"B": 1, "C": 2, "M": 3, "X": 4}
    rank_to_class = {1: "B", 2: "C", 3: "M", 4: "X"}

    fl = flares_df.copy().reset_index(drop=True)
    fl["flare_id"] = fl.index
    fl["class_letter"] = fl["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    unmapped = set(fl["class_letter"].unique()) - set(rank_map.keys())
    assert not unmapped, f"Unexpected flare class letters: {unmapped}"
    fl["flare_rank"] = fl["class_letter"].map(rank_map).astype("int8")
    fl["ar_noaanum"] = pd.to_numeric(fl["ar_noaanum"], errors="coerce").fillna(0).astype("int64")

    # Only flares with assigned NOAA AR > 0 can match a HARP
    fl_assigned = fl[fl["ar_noaanum"] > 0].copy()
    fl_by_harp = fl_assigned.merge(harp_map, left_on="ar_noaanum", right_on="NOAA_AR_MAPPED", how="inner")

    # Vectorized join on HARPNUM using minimal columns
    sharp_keys = sharp_df[["HARPNUM", "T_REC"]].copy()
    sharp_keys["row_id"] = sharp_keys.index

    merged = sharp_keys.merge(
        fl_by_harp[["HARPNUM", "flare_id", "event_starttime", "flare_rank", "class_letter"]],
        on="HARPNUM",
        how="inner",
    )

    window = pd.Timedelta(hours=24)
    # Interval: (T, T + 24h] -> event_starttime > T and event_starttime <= T + 24h
    mask = (merged["event_starttime"] > merged["T_REC"]) & (merged["event_starttime"] <= (merged["T_REC"] + window))
    valid_matches = merged[mask]

    if not valid_matches.empty:
        best_rank = valid_matches.groupby("row_id")["flare_rank"].max()
        sharp_df.loc[best_rank.index, "classification"] = best_rank.map(rank_to_class)
        sharp_df["flare"] = sharp_df["classification"].isin(["M", "X"]).astype("int8")

    return sharp_df, valid_matches


def brute_force_verify(sharp_df: pd.DataFrame, flares_df: pd.DataFrame, harp_map_path: str, n_sample: int = 2000, seed: int = 42):
    # Independent plain-Python loop over raw mapping dict and raw flare list
    harp_to_ars = {}
    with open(harp_map_path, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            h = int(parts[0])
            ars = set()
            for tok in parts[1].split(","):
                tok = tok.strip()
                if tok.isdigit() and int(tok) > 0:
                    ars.add(int(tok))
            if ars:
                harp_to_ars[h] = ars

    rank_map = {"B": 1, "C": 2, "M": 3, "X": 4}
    rank_to_class = {0: "Non-flare", 1: "B", 2: "C", 3: "M", 4: "X"}
    flare_records = []
    for _, r in flares_df.iterrows():
        ar = int(r["ar_noaanum"])
        if ar <= 0:
            continue
        cls = str(r["fl_goescls"]).strip()[0].upper()
        flare_records.append((r["event_starttime"], cls, rank_map[cls], ar))

    sample = sharp_df.sample(n=n_sample, random_state=seed)
    delta_24h = pd.Timedelta(hours=24)
    mismatches = []

    for idx, row in sample.iterrows():
        h = int(row["HARPNUM"])
        t_rec = row["T_REC"]
        t_end = t_rec + delta_24h
        ar_set = harp_to_ars.get(h, set())

        best_r = 0
        if ar_set:
            for ev_t, cls, rk, ar in flare_records:
                if ar in ar_set and (t_rec < ev_t <= t_end):
                    if rk > best_r:
                        best_r = rk

        bf_class = rank_to_class[best_r]
        bf_flare = 1 if bf_class in ("M", "X") else 0

        if int(row["flare"]) != bf_flare or row["classification"] != bf_class:
            mismatches.append({
                "row_idx": idx,
                "HARPNUM": h,
                "T_REC": t_rec,
                "vec_flare": int(row["flare"]),
                "bf_flare": bf_flare,
                "vec_class": row["classification"],
                "bf_class": bf_class,
            })

    print(f"\n=== BRUTE-FORCE VERIFICATION (n={n_sample}, seed={seed}) ===")
    print(f"Mismatches found: {len(mismatches)}")
    if mismatches:
        print(pd.DataFrame(mismatches).to_string(index=False))
    return mismatches


def report_statistics(sharp_df: pd.DataFrame, flares_df: pd.DataFrame, harp_map: pd.DataFrame, valid_matches: pd.DataFrame):
    total_rows = len(sharp_df)
    total_pos = int(sharp_df["flare"].sum())
    uniq_harps = int(sharp_df["HARPNUM"].nunique())
    pos_harps = int(sharp_df.loc[sharp_df["flare"] == 1, "HARPNUM"].nunique())

    print("\n=== OVERALL DATASET SUMMARY ===")
    print(f"Total SHARP rows: {total_rows}")
    print(f"Total positive (M/X) rows: {total_pos} ({100.0 * total_pos / total_rows:.3f}%)")
    print(f"Total negative rows: {total_rows - total_pos}")
    print(f"Unique HARPNUMs: {uniq_harps} (with >=1 positive record: {pos_harps})")
    print("\nMulti-class label distribution ('classification'):")
    print(sharp_df["classification"].value_counts().to_string())

    # Positives per month table
    s_tmp = sharp_df[["T_REC", "flare", "classification"]].copy()
    s_tmp["month"] = s_tmp["T_REC"].dt.to_period("M").astype(str)
    monthly = s_tmp.groupby("month").agg(
        total_rows=("flare", "size"),
        positives=("flare", "sum"),
        M_rows=("classification", lambda s: int((s == "M").sum())),
        X_rows=("classification", lambda s: int((s == "X").sum())),
        C_rows=("classification", lambda s: int((s == "C").sum())),
        B_rows=("classification", lambda s: int((s == "B").sum())),
    )
    monthly["pos_pct"] = (100.0 * monthly["positives"] / monthly["total_rows"]).round(3)
    print("\n=== POSITIVES PER MONTH (UTC) ===")
    print(monthly.to_string())

    # Flare-level coverage analysis
    fl = flares_df.copy().reset_index(drop=True)
    fl["flare_id"] = fl.index
    fl["class_letter"] = fl["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl["ar_noaanum"] = pd.to_numeric(fl["ar_noaanum"], errors="coerce").fillna(0).astype("int64")
    fl_mx = fl[fl["class_letter"].isin(["M", "X"])].copy()

    sharp_harps = set(sharp_df["HARPNUM"].unique())
    ar_to_harps = harp_map.groupby("NOAA_AR_MAPPED")["HARPNUM"].apply(set).to_dict()

    def has_sharp_harp(ar_val: int) -> bool:
        if ar_val <= 0:
            return False
        harps = ar_to_harps.get(ar_val, set())
        return len(harps & sharp_harps) > 0

    fl_mx["has_sharp_harp"] = fl_mx["ar_noaanum"].apply(has_sharp_harp)
    matched_mx_ids = set(valid_matches.loc[valid_matches["class_letter"].isin(["M", "X"]), "flare_id"].unique())
    fl_mx["has_positive_record"] = fl_mx["flare_id"].isin(matched_mx_ids)

    # Also show 2014-2015 calendar subset vs full combined catalog (which includes 2016-01-01 M2.3)
    fl_mx_14_15 = fl_mx[fl_mx["event_starttime"] < pd.Timestamp("2016-01-01")]

    for label, sub in [("All combined catalog M/X flares (2014-01-01..2016-01-02)", fl_mx),
                       ("Calendar 2014-2015 M/X flares", fl_mx_14_15)]:
        n_tot = len(sub)
        n_no_harp = int((~sub["has_sharp_harp"]).sum())
        n_ar0 = int((sub["ar_noaanum"] <= 0).sum())
        n_ar_nomap = int(((sub["ar_noaanum"] > 0) & (~sub["ar_noaanum"].isin(ar_to_harps.keys()))).sum())
        n_harp_not_in_sharp = int(((sub["ar_noaanum"] > 0) & (sub["ar_noaanum"].isin(ar_to_harps.keys())) & (~sub["has_sharp_harp"])).sum())
        n_with_pos = int(sub["has_positive_record"].sum())
        print(f"\n=== M/X EVENT COVERAGE: {label} ===")
        print(f"Total M/X catalog flares: {n_tot}")
        print(f"M/X flares with NO matching HARP in SHARP data: {n_no_harp} "
              f"(ar_noaanum==0: {n_ar0}, AR not in JSOC map: {n_ar_nomap}, mapped HARP absent from SHARP data: {n_harp_not_in_sharp})")
        print(f"M/X flares with >=1 positive SHARP record: {n_with_pos}")
        unmatched_with_harp = sub[sub["has_sharp_harp"] & (~sub["has_positive_record"])]
        print(f"M/X flares with a SHARP HARP present in dataset, but 0 positive records in (T, T+24h]: {len(unmatched_with_harp)}")
        if not unmatched_with_harp.empty:
            print(unmatched_with_harp[["event_starttime", "fl_goescls", "ar_noaanum"]].to_string(index=False))


def main():
    sharp_df = load_sharp_2014_2015(SHARP_DIR)
    flares_df = pd.read_parquet(FLARE_PATH)
    harp_map = load_harp_map(HARP_MAP_PATH)
    print(f"Loaded JSOC HARP map: {harp_map['HARPNUM'].nunique()} HARPs, {len(harp_map)} (HARPNUM, NOAA_AR) pairs")

    labeled_df, valid_matches = label_vectorized(sharp_df, flares_df, harp_map)
    mismatches = brute_force_verify(labeled_df, flares_df, HARP_MAP_PATH, n_sample=2000, seed=42)
    assert len(mismatches) == 0, f"Verification failed with {len(mismatches)} mismatches!"

    report_statistics(labeled_df, flares_df, harp_map, valid_matches)

    labeled_df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nSaved labeled dataset to {OUT_PARQUET} ({os.path.getsize(OUT_PARQUET)} bytes)")


if __name__ == "__main__":
    main()
