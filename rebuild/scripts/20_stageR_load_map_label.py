import os
import glob
import numpy as np
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FILL_DIR = os.path.join(BASE, "rebuild", "raw_sharp_fill")
OLD_LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
FLARE_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")

OUT_LABELED_FULL = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
OUT_EXCLUDED_FULL = os.path.join(BASE, "rebuild", "reference", "excluded_windows_full.csv")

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


def load_full_sharp() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(FILL_DIR, "*.parquet")))
    assert len(files) == 730, f"Expected 730 files in {FILL_DIR}, got {len(files)}"
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    raw_count = len(df)
    df["HARPNUM"] = pd.to_numeric(df["HARPNUM"], errors="raise").astype("int64")
    df["NOAA_AR"] = pd.to_numeric(df["NOAA_AR"], errors="coerce").fillna(0).astype("int64")
    df["NOAA_ARS"] = df["NOAA_ARS"].astype(str)
    df["T_REC_TAI"] = df["T_REC"].astype(str)
    df["T_REC_TAI_dt"] = pd.to_datetime(df["T_REC_TAI"], format="%Y.%m.%d_%H:%M:%S_TAI")

    dup_cnt = int(df.duplicated(subset=["HARPNUM", "T_REC_TAI"]).sum())
    assert dup_cnt == 0, f"Unexpected duplicate (HARPNUM, T_REC_TAI) count: {dup_cnt}"

    df["T_REC"] = tai_series_to_utc(df["T_REC_TAI"])
    df = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)

    # Leap-second boundary check (2015-06-30 / 2015-07-01 00:00:00 UTC)
    tai_naive = df["T_REC_TAI_dt"]
    offsets = (tai_naive - df["T_REC"]).dt.total_seconds()
    pre = offsets[df["T_REC"] < pd.Timestamp("2015-07-01 00:00:00")]
    post = offsets[df["T_REC"] >= pd.Timestamp("2015-07-01 00:00:00")]
    assert (pre == 35.0).all(), f"Pre-leap offset error: {pre.unique()}"
    assert (post == 36.0).all(), f"Post-leap offset error: {post.unique()}"

    leap_ts = pd.Timestamp("2015-07-01 00:00:00")
    near_leap = df[(df["T_REC"] - leap_ts).abs() <= pd.Timedelta(seconds=60)]
    print("=== 1. LOAD & LEAP-SECOND BOUNDARY ===")
    print(f"Files loaded: {len(files)} | Raw rows: {raw_count} | Unique HARPNUMs: {df['HARPNUM'].nunique()}")
    print(f"UTC T_REC range: {df['T_REC'].min()} to {df['T_REC'].max()}")
    print(f"Verified TAI-UTC: 35s for {len(pre)} rows (<2015-07-01 UTC), 36s for {len(post)} rows (>=2015-07-01 UTC)")
    print(f"Rows within 60s of leap-second boundary (2015-07-01 00:00:00 UTC): {len(near_leap)}")
    if not near_leap.empty:
        print("  Distinct timestamps within 60s of boundary:")
        print(near_leap[["T_REC", "T_REC_TAI"]].drop_duplicates().sort_values("T_REC").to_string(index=False))
    return df


def check_containment(new_df: pd.DataFrame):
    print("\n=== 2. CONTAINMENT CHECK VS OLD labeled_dataset.parquet ===")
    old_df = pd.read_parquet(OLD_LABELED_PATH)
    old_keys = set(zip(old_df["HARPNUM"].astype("int64"), old_df["T_REC_TAI"].astype(str)))
    new_keys = set(zip(new_df["HARPNUM"].astype("int64"), new_df["T_REC_TAI"].astype(str)))
    missing = old_keys - new_keys
    print(f"Old labeled_dataset keys: {len(old_keys)} | New keys: {len(new_keys)}")
    print(f"Old keys missing from new table: {len(missing)}")
    assert len(missing) == 0, f"{len(missing)} old keys missing from new table!"

    merged = old_df[["HARPNUM", "T_REC_TAI"] + BASE_17].merge(
        new_df[["HARPNUM", "T_REC_TAI"] + BASE_17],
        on=["HARPNUM", "T_REC_TAI"],
        how="inner",
        suffixes=("_old", "_new"),
    )
    assert len(merged) == len(old_df)

    any_diff = np.zeros(len(merged), dtype=bool)
    max_finite_diff = 0.0
    max_diff_col = ""
    for c in BASE_17:
        vo = pd.to_numeric(merged[f"{c}_old"], errors="coerce").values
        vn = pd.to_numeric(merged[f"{c}_new"], errors="coerce").values
        eq_special = (np.isnan(vo) & np.isnan(vn)) | (np.isposinf(vo) & np.isposinf(vn)) | (np.isneginf(vo) & np.isneginf(vn))
        both_fin = np.isfinite(vo) & np.isfinite(vn)
        diff = np.where(both_fin, np.abs(vo - vn), np.where(eq_special, 0.0, np.inf))
        any_diff |= (diff > 1e-12)
        fin_d = diff[both_fin]
        if len(fin_d) > 0 and float(fin_d.max()) > max_finite_diff:
            max_finite_diff = float(fin_d.max())
            max_diff_col = c

    print(f"Old keys whose 17 base features differ from new ones: {int(any_diff.sum())} / {len(merged)}")
    print(f"Max finite absolute difference across 17 base features: {max_finite_diff:.3e} ({max_diff_col})")


def build_ar_maps(new_df: pd.DataFrame):
    print("\n=== 3. HARP-TO-AR MAP (JSOC FILE + NOAA_AR + NOAA_ARS) ===")
    hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm_exp = hm.assign(AR=hm["NOAA_ARS"].fillna("").str.split(",")).explode("AR")
    hm_exp["AR"] = pd.to_numeric(hm_exp["AR"], errors="coerce")
    hm_exp = hm_exp.dropna(subset=["AR"])
    hm_exp["AR"] = hm_exp["AR"].astype("int64")
    hm_exp = hm_exp[hm_exp["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates().reset_index(drop=True)
    jsoc_pairs = set(zip(hm_exp["HARPNUM"], hm_exp["AR"]))

    # NOAA_AR column in new_df
    na_df = new_df.loc[new_df["NOAA_AR"] > 0, ["HARPNUM", "NOAA_AR"]].drop_duplicates()
    na_pairs = set(zip(na_df["HARPNUM"].astype("int64"), na_df["NOAA_AR"].astype("int64")))
    extra_from_na = na_pairs - jsoc_pairs

    # NOAA_ARS column in new_df
    s_ars = new_df[["HARPNUM", "NOAA_ARS"]].drop_duplicates().copy()
    s_ars = s_ars[~s_ars["NOAA_ARS"].str.strip().isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])]
    s_ars = s_ars.assign(AR=s_ars["NOAA_ARS"].str.split(",")).explode("AR")
    s_ars["AR"] = pd.to_numeric(s_ars["AR"], errors="coerce")
    s_ars = s_ars.dropna(subset=["AR"])
    s_ars["AR"] = s_ars["AR"].astype("int64")
    s_ars = s_ars[s_ars["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates()
    nars_pairs = set(zip(s_ars["HARPNUM"], s_ars["AR"]))
    extra_from_nars = nars_pairs - jsoc_pairs

    union_pairs = jsoc_pairs | na_pairs | nars_pairs
    union_df = pd.DataFrame(sorted(union_pairs), columns=["HARPNUM", "AR"])

    print(f"JSOC file pairs: {len(jsoc_pairs)} ({hm_exp['HARPNUM'].nunique()} HARPs)")
    print(f"Pairs added beyond JSOC file by NOAA_AR column:  {len(extra_from_na)} -> {sorted(extra_from_na)[:20]}")
    print(f"Pairs added beyond JSOC file by NOAA_ARS column: {len(extra_from_nars)} -> {sorted(extra_from_nars)[:20]}")
    print(f"Total pairs in union map: {len(union_pairs)} ({union_df['HARPNUM'].nunique()} HARPs)")
    return hm_exp, union_df


def label_vectorized(sharp_df: pd.DataFrame, flares_df: pd.DataFrame, map_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = sharp_df.copy()
    out["classification"] = "Non-flare"
    out["flare"] = np.int8(0)

    rank_map = {"B": 1, "C": 2, "M": 3, "X": 4}
    rank_to_class = {1: "B", 2: "C", 3: "M", 4: "X"}

    fl = flares_df.copy().reset_index(drop=True)
    fl["flare_id"] = fl.index
    fl["class_letter"] = fl["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl["flare_rank"] = fl["class_letter"].map(rank_map).astype("int8")
    fl["ar_noaanum"] = pd.to_numeric(fl["ar_noaanum"], errors="coerce").fillna(0).astype("int64")

    fl_assigned = fl[fl["ar_noaanum"] > 0].copy()
    fl_by_harp = fl_assigned.merge(map_df, left_on="ar_noaanum", right_on="AR", how="inner")

    sharp_keys = out[["HARPNUM", "T_REC"]].copy()
    sharp_keys["row_id"] = sharp_keys.index

    merged = sharp_keys.merge(
        fl_by_harp[["HARPNUM", "flare_id", "event_starttime", "flare_rank", "class_letter"]],
        on="HARPNUM",
        how="inner",
    )
    window = pd.Timedelta(hours=24)
    mask = (merged["event_starttime"] > merged["T_REC"]) & (merged["event_starttime"] <= (merged["T_REC"] + window))
    valid_matches = merged[mask]

    if not valid_matches.empty:
        best_rank = valid_matches.groupby("row_id")["flare_rank"].max()
        out.loc[best_rank.index, "classification"] = best_rank.map(rank_to_class)
        out["flare"] = out["classification"].isin(["M", "X"]).astype("int8")

    return out, valid_matches


def brute_force_verify_samples(labeled_df: pd.DataFrame, flares_df: pd.DataFrame, union_map_df: pd.DataFrame):
    print("\n=== 4. BRUTE-FORCE LABEL VERIFICATION (3 SAMPLES) ===")
    harp_to_ars = {}
    for h, grp in union_map_df.groupby("HARPNUM"):
        harp_to_ars[int(h)] = set(grp["AR"].astype(int).tolist())

    rank_map = {"B": 1, "C": 2, "M": 3, "X": 4}
    rank_to_class = {0: "Non-flare", 1: "B", 2: "C", 3: "M", 4: "X"}
    flare_records = []
    for _, r in flares_df.iterrows():
        ar = int(r["ar_noaanum"])
        if ar <= 0:
            continue
        cls = str(r["fl_goescls"]).strip()[0].upper()
        flare_records.append((r["event_starttime"], cls, rank_map[cls], ar))

    # Build index of rows whose window edge (T or T+24h) is within 5 min of an AR-matched flare start
    fl_df = flares_df[flares_df["ar_noaanum"] > 0].copy()
    fl_harp = fl_df.merge(union_map_df, left_on="ar_noaanum", right_on="AR", how="inner")
    keys = labeled_df[["HARPNUM", "T_REC"]].copy()
    keys["row_id"] = keys.index
    edge_join = keys.merge(fl_harp[["HARPNUM", "event_starttime"]], on="HARPNUM", how="inner")
    tol5 = pd.Timedelta(minutes=5)
    d24 = pd.Timedelta(hours=24)
    near_edge_mask = (
        ((edge_join["T_REC"] - edge_join["event_starttime"]).abs() <= tol5) |
        (((edge_join["T_REC"] + d24) - edge_join["event_starttime"]).abs() <= tol5)
    )
    edge_row_ids = sorted(edge_join.loc[near_edge_mask, "row_id"].unique().tolist())
    print(f"Records with window edge (T or T+24h) within 5m of an AR-matched flare: {len(edge_row_ids)}")

    s1 = labeled_df.sample(n=2000, random_state=42)
    s2 = labeled_df[labeled_df["flare"] == 1].sample(n=500, random_state=42)
    s3 = labeled_df.loc[edge_row_ids].sample(n=500, random_state=42)

    for sname, samp in [
        ("Sample 1: 2,000 random records (seed 42)", s1),
        ("Sample 2: 500 positive records (seed 42)", s2),
        ("Sample 3: 500 window-edge records <=5m (seed 42)", s3),
    ]:
        mismatches = []
        for idx, row in samp.iterrows():
            h = int(row["HARPNUM"])
            t_rec = row["T_REC"]
            t_end = t_rec + d24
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
                mismatches.append((idx, h, t_rec, int(row["flare"]), bf_flare, row["classification"], bf_class))
        print(f"  {sname}: checked={len(samp)}, mismatches={len(mismatches)}")
        assert len(mismatches) == 0, f"Mismatches in {sname}: {mismatches[:5]}"


def derive_exclusion_and_report(labeled_df: pd.DataFrame, flares_df: pd.DataFrame, union_map_df: pd.DataFrame, valid_matches: pd.DataFrame):
    print("\n=== 5. EXCLUSION WINDOW RE-DERIVATION & UNMATCHED M/X FLARES ===")
    mapped_ars = set(union_map_df["AR"].unique())
    mapped_harps = set(union_map_df["HARPNUM"].unique())
    sharp_harps = set(labeled_df["HARPNUM"].unique())
    ar_to_harps = union_map_df.groupby("AR")["HARPNUM"].apply(set).to_dict()

    fl = flares_df.copy().reset_index(drop=True)
    fl["flare_id"] = fl.index
    fl["class_letter"] = fl["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl["ar_noaanum"] = pd.to_numeric(fl["ar_noaanum"], errors="coerce").fillna(0).astype("int64")
    fl_mx = fl[fl["class_letter"].isin(["M", "X"])].copy()

    t_utc_arr = labeled_df["T_REC"].sort_values().values.astype("datetime64[ns]")
    d24_ns = np.timedelta64(24, "h")

    def sharp_rows_in_prev_24h(t_ev: pd.Timestamp) -> int:
        t1 = np.datetime64(t_ev.to_datetime64())
        t0 = t1 - d24_ns
        return int(np.searchsorted(t_utc_arr, t1, side="right") - np.searchsorted(t_utc_arr, t0, side="left"))

    fl_mx["in_union_map"] = fl_mx["ar_noaanum"].isin(mapped_ars)
    fl_mx["sharp_rows_24h"] = fl_mx["event_starttime"].apply(sharp_rows_in_prev_24h)
    fl_mx["has_sharp_harp"] = fl_mx["ar_noaanum"].apply(lambda a: bool(ar_to_harps.get(a, set()) & sharp_harps) if a > 0 else False)
    matched_mx_ids = set(valid_matches.loc[valid_matches["class_letter"].isin(["M", "X"]), "flare_id"].unique())
    fl_mx["has_positive_record"] = fl_mx["flare_id"].isin(matched_mx_ids)

    # Unmapped nonzero ARs with SHARP records in preceding 24h
    blackout_flares = fl_mx[(fl_mx["ar_noaanum"] > 0) & (~fl_mx["in_union_map"]) & (fl_mx["sharp_rows_24h"] > 0)]
    print(f"Flares with ar_noaanum>0, NOT in union map, and >0 SHARP rows in [T-24h, T]: {len(blackout_flares)}")
    print(blackout_flares[["event_starttime", "fl_goescls", "ar_noaanum", "sharp_rows_24h"]].to_string(index=False))

    # Daily mapping coverage across 2014-08-01..2014-10-10 in full data
    tmp = labeled_df[["T_REC", "HARPNUM"]].copy()
    tmp["has_map"] = tmp["HARPNUM"].isin(mapped_harps)
    win_aug_oct = tmp[(tmp["T_REC"] >= "2014-08-01") & (tmp["T_REC"] <= "2014-10-10")].copy()
    win_aug_oct["date_utc"] = win_aug_oct["T_REC"].dt.strftime("%Y-%m-%d")
    by_day = win_aug_oct.groupby("date_utc").agg(total_rows=("HARPNUM", "size"), mapped_rows=("has_map", "sum"))
    print("\nDaily mapped vs total SHARP rows (2014-08-12 to 2014-10-05 UTC):")
    print(by_day.loc["2014-08-12":"2014-10-05"].to_string())

    pre_last = win_aug_oct[(win_aug_oct["T_REC"] < "2014-09-01") & win_aug_oct["has_map"]]["T_REC"].max()
    post_first = win_aug_oct[(win_aug_oct["T_REC"] >= "2014-09-01") & win_aug_oct["has_map"]]["T_REC"].min()
    print(f"\nLast mapped SHARP row before blackout: {pre_last}")
    print(f"First mapped SHARP row after blackout: {post_first}")

    # Re-derived blackout windows (dropping the 4 zero-row-day entries)
    t_full_start = (pre_last + pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
    t_full_end = (post_first - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
    # Tail ends at end of UTC day of last unmapped blackout flare (2014-10-02 23:59:59)
    last_blackout_flare_day = blackout_flares["event_starttime"].max().strftime("%Y-%m-%d 23:59:59")

    windows = [
        {
            "window_id": "jsoc_noaa_map_blackout_full",
            "start_utc": t_full_start,
            "end_utc": t_full_end,
            "kind": "unmapped_jsoc_noaa_ar",
            "reason": "100% JSOC NOAA-AR mapping blackout on full data (0 mapped HARPs; ARs 12146-12171 unmapped)",
        },
        {
            "window_id": "jsoc_noaa_map_blackout_tail",
            "start_utc": post_first.strftime("%Y-%m-%d %H:%M:%S"),
            "end_utc": last_blackout_flare_day,
            "kind": "partial_unmapped_jsoc_noaa_ar",
            "reason": "Partial blackout tail: ARs 12177+ mapped, while flare-producing ARs 12172 & 12173 remain unmapped (4 M-flares incl M7.3)",
        },
    ]

    w_rows = []
    excl_mask = np.zeros(len(labeled_df), dtype=bool)
    for w in windows:
        t0, t1 = pd.Timestamp(w["start_utc"]), pd.Timestamp(w["end_utc"])
        m = (labeled_df["T_REC"] >= t0) & (labeled_df["T_REC"] <= t1)
        excl_mask |= m.values
        w_out = dict(w)
        w_out["sharp_rows_affected"] = int(m.sum())
        w_out["positive_rows_in_window"] = int(labeled_df.loc[m, "flare"].sum())
        w_rows.append(w_out)

    excl_df = pd.DataFrame(w_rows)
    excl_df.to_csv(OUT_EXCLUDED_FULL, index=False)
    print(f"\nWrote {OUT_EXCLUDED_FULL}:")
    print(excl_df[["window_id", "start_utc", "end_utc", "sharp_rows_affected", "positive_rows_in_window"]].to_string(index=False))
    print(f"Combined exclusion [2014-08-15..2014-10-02]: rows={int(excl_mask.sum())}, positives={int(labeled_df.loc[excl_mask, 'flare'].sum())}")

    # M/X flare breakdown
    unmatched = fl_mx[~fl_mx["has_positive_record"]].copy()
    w_start_all = pd.Timestamp(windows[0]["start_utc"])
    w_end_all = pd.Timestamp(windows[1]["end_utc"])
    unmatched["cat"] = np.where(
        unmatched["ar_noaanum"] == 0,
        "ar_noaanum_0",
        np.where((unmatched["event_starttime"] >= w_start_all) & (unmatched["event_starttime"] <= w_end_all), "inside_exclusion_window", "elsewhere"),
    )
    print(f"\nM/X flares overall: total={len(fl_mx)}, with >=1 positive SHARP record={int(fl_mx['has_positive_record'].sum())}, unmatched={len(unmatched)}")
    print("Unmatched M/X flares breakdown:")
    print(unmatched["cat"].value_counts().to_string())
    if not unmatched[unmatched["cat"] == "elsewhere"].empty:
        print("\nUnmatched M/X flares 'elsewhere':")
        print(unmatched[unmatched["cat"] == "elsewhere"][["event_starttime", "fl_goescls", "ar_noaanum", "in_union_map", "has_sharp_harp"]].to_string(index=False))

    # Overall and monthly summary
    print("\n=== 6. FULL LABELED DATASET SUMMARY ===")
    print(f"Rows: {len(labeled_df)} | Positives: {int(labeled_df['flare'].sum())} ({100.0*labeled_df['flare'].mean():.3f}%) | "
          f"HARPs: {labeled_df['HARPNUM'].nunique()} | Flaring HARPs: {labeled_df.loc[labeled_df['flare']==1, 'HARPNUM'].nunique()}")
    print("Classification counts:\n" + labeled_df["classification"].value_counts().to_string())

    tmp_m = labeled_df[["T_REC", "flare", "classification"]].copy()
    tmp_m["month"] = tmp_m["T_REC"].dt.to_period("M").astype(str)
    monthly = tmp_m.groupby("month").agg(
        rows=("flare", "size"),
        positives=("flare", "sum"),
        M_rows=("classification", lambda s: int((s == "M").sum())),
        X_rows=("classification", lambda s: int((s == "X").sum())),
    )
    monthly["pos_pct"] = (100.0 * monthly["positives"] / monthly["rows"]).round(3)
    print("\nPositives per month (UTC):")
    print(monthly.to_string())

    # Interval distribution on full data
    t_diff = labeled_df.groupby("HARPNUM")["T_REC_TAI_dt"].diff().dropna().dt.total_seconds() / 60.0
    n_int = len(t_diff)
    print("\n=== 7. INTERVAL DISTRIBUTION ON FULL DATA ===")
    print(f"Total consecutive intervals: {n_int}")
    for lbl, m in [
        ("Exactly 12 min", t_diff == 12.0),
        ("Exactly 24 min", t_diff == 24.0),
        ("36-60 min (24, 60]", (t_diff > 24.0) & (t_diff <= 60.0)),
        ("1-6 h (60, 360]", (t_diff > 60.0) & (t_diff <= 360.0)),
        ("Over 6 h (> 360)", t_diff > 360.0),
        ("Other (<12 or 12<x<24)", ~((t_diff == 12.0) | (t_diff == 24.0) | ((t_diff > 24.0) & (t_diff <= 60.0)) | ((t_diff > 60.0) & (t_diff <= 360.0)) | (t_diff > 360.0))),
    ]:
        c = int(m.sum())
        print(f"  {lbl:24s}: {c:7d} ({100.0*c/n_int:6.3f}%)")


def main():
    sharp_df = load_full_sharp()
    check_containment(sharp_df)
    jsoc_map_df, union_map_df = build_ar_maps(sharp_df)

    flares_df = pd.read_parquet(FLARE_PATH)
    labeled_union, valid_union = label_vectorized(sharp_df, flares_df, union_map_df)
    labeled_jsoc, _ = label_vectorized(sharp_df, flares_df, jsoc_map_df)

    diff_flare = int((labeled_union["flare"] != labeled_jsoc["flare"]).sum())
    diff_cls = int((labeled_union["classification"] != labeled_jsoc["classification"]).sum())
    print(f"\nLabel differences (union map vs JSOC-only file): flare={diff_flare}, classification={diff_cls}")

    brute_force_verify_samples(labeled_union, flares_df, union_map_df)
    derive_exclusion_and_report(labeled_union, flares_df, union_map_df, valid_union)

    labeled_union.to_parquet(OUT_LABELED_FULL, index=False)
    print(f"\nSaved {OUT_LABELED_FULL} ({os.path.getsize(OUT_LABELED_FULL)} bytes)")


if __name__ == "__main__":
    main()
