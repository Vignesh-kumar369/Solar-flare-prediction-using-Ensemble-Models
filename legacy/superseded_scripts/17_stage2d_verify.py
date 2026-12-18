import os
import glob
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import drms
import numpy as np
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
SHARP_DIR = os.path.join(BASE, "raw_sharp_data_parquet_new")
FILL_DIR = os.path.join(BASE, "rebuild", "raw_sharp_fill")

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


def drms_count_utc_day(day_str: str):
    dc = drms.Client()
    next_str = (pd.Timestamp(day_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q_str = f"hmi.sharp_720s[][{day_str.replace('-', '.')}_00:00:00_TAI-{next_str.replace('-', '.')}_00:01:00_TAI]"
    for attempt in range(3):
        try:
            res = dc.query(q_str, key="T_REC")
            if res is None or len(res) == 0:
                return day_str, 0, None
            t_utc = tai_series_to_utc(res["T_REC"])
            cnt = int((t_utc.dt.strftime("%Y-%m-%d") == day_str).sum())
            return day_str, cnt, None
        except Exception as e:
            err = str(e)
            if attempt < 2:
                time.sleep((attempt + 1) * 3)
    return day_str, -1, err


def main():
    lab = pd.read_parquet(LABELED_PATH)
    lab["utc_date"] = lab["T_REC"].dt.strftime("%Y-%m-%d")
    lab_day_counts = lab.groupby("utc_date").size().to_dict()

    all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    days_175 = sorted([d for d in all_days if lab_day_counts.get(d, 0) <= 50])
    other_555 = sorted(set(all_days) - set(days_175))
    ctrl_30 = sorted(random.Random(42).sample(other_555, 30))

    # =========================================================
    # 1. COMPLETENESS CHECK (175 downloaded + 30 control days)
    # =========================================================
    fill_files = sorted(glob.glob(os.path.join(FILL_DIR, "*.parquet")))
    fill_days = [os.path.basename(f).replace(".parquet", "") for f in fill_files]
    print(f"=== COMPLETENESS CHECK: {len(fill_days)} DOWNLOADED DAYS & {len(ctrl_30)} CONTROL DAYS ===", flush=True)

    fill_counts = {}
    for f in fill_files:
        d = os.path.basename(f).replace(".parquet", "")
        fill_counts[d] = len(pd.read_parquet(f, columns=["T_REC"]))

    # Query drms counts in parallel (4 threads; drms.Client uses stateless HTTP)
    all_check_days = sorted(set(fill_days) | set(ctrl_30))
    jsoc_counts = {}
    jsoc_errs = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(drms_count_utc_day, d): d for d in all_check_days}
        for i, fut in enumerate(as_completed(futs), 1):
            d, cnt, err = fut.result()
            jsoc_counts[d] = cnt
            if err:
                jsoc_errs[d] = err
            if i % 40 == 0 or i == len(all_check_days):
                print(f"  Counted {i}/{len(all_check_days)} days via drms...", flush=True)

    # Summarize 175 downloaded days
    match_175 = short_175 = over_175 = err_175 = 0
    short_list_175 = []
    over_list_175 = []
    for d in fill_days:
        jc = jsoc_counts[d]
        fc = fill_counts[d]
        if jc < 0:
            err_175 += 1
        elif fc == jc:
            match_175 += 1
        elif fc < jc:
            short_175 += 1
            short_list_175.append((d, fc, jc))
        else:
            over_175 += 1
            over_list_175.append((d, fc, jc))

    print(f"\nDownloaded days ({len(fill_days)}):")
    print(f"  matching={match_175}, short={short_175}, over-complete={over_175}, query_errors={err_175}")
    if short_list_175:
        print(f"  Short downloaded days (first 10): {short_list_175[:10]}")
    if over_list_175:
        print(f"  Over-complete downloaded days (first 10): {over_list_175[:10]}")

    # Summarize 30 control days (both labeled_dataset UTC-day count AND raw file own-UTC-day count)
    ctrl_match_lab = ctrl_short_lab = ctrl_over_lab = ctrl_err = 0
    ctrl_match_raw = ctrl_short_raw = ctrl_over_raw = 0
    print("\nControl 30 days detail (labeled_dataset UTC-day vs JSOC count, and raw_file own-UTC vs JSOC count):")
    for d in ctrl_30:
        jc = jsoc_counts[d]
        lc = lab_day_counts.get(d, 0)
        raw_p = os.path.join(SHARP_DIR, f"{d}.parquet")
        if os.path.exists(raw_p):
            rt = tai_series_to_utc(pd.read_parquet(raw_p, columns=["T_REC"])["T_REC"])
            rc = int((rt.dt.strftime("%Y-%m-%d") == d).sum())
        else:
            rc = 0
        if jc < 0:
            ctrl_err += 1
            st_l = st_r = "ERR"
        else:
            if lc == jc:
                ctrl_match_lab += 1; st_l = "MATCH"
            elif lc < jc:
                ctrl_short_lab += 1; st_l = f"SHORT({lc-jc})"
            else:
                ctrl_over_lab += 1; st_l = f"OVER(+{lc-jc})"
            if rc == jc:
                ctrl_match_raw += 1; st_r = "MATCH"
            elif rc < jc:
                ctrl_short_raw += 1; st_r = f"SHORT({rc-jc})"
            else:
                ctrl_over_raw += 1; st_r = f"OVER(+{rc-jc})"
        print(f"  {d}: JSOC={jc:4d} | labeled_UTC={lc:4d} [{st_l}] | raw_file_own_UTC={rc:4d} [{st_r}]")

    print(f"\nControl 30 summary (vs labeled_dataset UTC-day count): matching={ctrl_match_lab}, short={ctrl_short_lab}, over-complete={ctrl_over_lab}, errors={ctrl_err}")
    print(f"Control 30 summary (vs raw file own-UTC count):       matching={ctrl_match_raw}, short={ctrl_short_raw}, over-complete={ctrl_over_raw}, errors={ctrl_err}")

    # =========================================================
    # 2. MERGE TEST (READ-ONLY, NO OUTPUT FILE WRITTEN)
    # =========================================================
    print("\n=== MERGE TEST (READ-ONLY) ===")
    fill_dfs = [pd.read_parquet(f) for f in fill_files if os.path.getsize(f) > 0]
    fill_all = pd.concat([d for d in fill_dfs if len(d) > 0], ignore_index=True)
    fill_all["HARPNUM"] = pd.to_numeric(fill_all["HARPNUM"]).astype("int64")
    fill_all["T_REC_TAI"] = fill_all["T_REC"].astype(str)
    n_fill_raw = len(fill_all)
    fill_all = fill_all.drop_duplicates(subset=["HARPNUM", "T_REC_TAI"]).reset_index(drop=True)
    print(f"Fill rows total={n_fill_raw}, unique (HARPNUM, T_REC_TAI)={len(fill_all)}")

    k_fill = set(zip(fill_all["HARPNUM"], fill_all["T_REC_TAI"]))
    k_lab = set(zip(lab["HARPNUM"], lab["T_REC_TAI"]))
    n_new = len(k_fill - k_lab)
    n_ov = len(k_fill & k_lab)
    print(f"New keys (fill - existing): {n_new}")
    print(f"Overlapping keys (fill & existing): {n_ov}")

    ov_df = fill_all.merge(lab[["HARPNUM", "T_REC_TAI"] + BASE_17], on=["HARPNUM", "T_REC_TAI"], how="inner", suffixes=("_fill", "_lab"))
    assert len(ov_df) == n_ov

    any_diff_row = np.zeros(len(ov_df), dtype=bool)
    max_abs_diff = 0.0
    max_diff_col = ""
    for c in BASE_17:
        vf = pd.to_numeric(ov_df[f"{c}_fill"], errors="coerce").values
        vl = pd.to_numeric(ov_df[f"{c}_lab"], errors="coerce").values
        both_nan = np.isnan(vf) & np.isnan(vl)
        both_pinf = np.isposinf(vf) & np.isposinf(vl)
        both_ninf = np.isneginf(vf) & np.isneginf(vl)
        eq_special = both_nan | both_pinf | both_ninf
        both_fin = np.isfinite(vf) & np.isfinite(vl)
        diff = np.where(both_fin, np.abs(vf - vl), np.where(eq_special, 0.0, np.inf))
        col_diff_mask = diff > 1e-12
        any_diff_row |= col_diff_mask
        fin_diffs = diff[both_fin]
        if len(fin_diffs) > 0 and float(fin_diffs.max()) > max_abs_diff:
            max_abs_diff = float(fin_diffs.max())
            max_diff_col = c
        if col_diff_mask.any():
            print(f"  Diff in {c}: {int(col_diff_mask.sum())} rows (finite max={float(fin_diffs.max()) if len(fin_diffs)>0 else 0:.3e})")

    print(f"Overlapping keys where any of 17 base features differ: {int(any_diff_row.sum())} / {n_ov}")
    print(f"Max finite absolute difference across 17 base features: {max_abs_diff:.3e} (col={max_diff_col})")

    # Check 4 zero-row UTC days in 2014-08-15..2014-10-10
    print("\nZero-row UTC days in [2014-08-15, 2014-10-10] in raw_sharp_fill:")
    for d in ["2014-08-24", "2014-09-03", "2014-09-14", "2014-09-19"]:
        cnt = fill_counts.get(d, -1)
        print(f"  {d}: fill_rows={cnt}, jsoc_count={jsoc_counts.get(d, -1)}")

    # =========================================================
    # 3. MAPPING HOLE: 2014-08-15 TO 2014-10-02 NOAA_ARS CHECK
    # =========================================================
    print("\n=== MAPPING HOLE: HARPs IN 2014-08-15 TO 2014-10-02 (NOAA_ARS) ===")
    fill_all["T_REC_UTC"] = tai_series_to_utc(fill_all["T_REC_TAI"])
    fill_win = fill_all[(fill_all["T_REC_UTC"] >= "2014-08-15") & (fill_all["T_REC_UTC"] < "2014-10-03")]

    def summarize_noaa_ars(df_sub: pd.DataFrame, label: str):
        s = df_sub["NOAA_ARS"].astype(str).str.strip()
        non_empty_mask = ~s.isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])
        harps_tot = df_sub["HARPNUM"].nunique()
        harps_nonempty = df_sub.loc[non_empty_mask, "HARPNUM"].nunique()
        print(f"[{label}] rows={len(df_sub)}, unique HARPs={harps_tot}, HARPs with non-empty NOAA_ARS={harps_nonempty}")
        target_ars = set(range(12146, 12174))
        overlaps = {}
        for h, grp in df_sub.loc[non_empty_mask].groupby("HARPNUM"):
            vals = set()
            for raw_v in grp["NOAA_ARS"].astype(str).unique():
                for tok in raw_v.split(","):
                    tok = tok.strip()
                    if tok.isdigit() and int(tok) > 0:
                        vals.add(int(tok))
            if vals & target_ars:
                overlaps[int(h)] = sorted(vals)
        print(f"  HARPs overlapping ARs 12146..12173: {len(overlaps)}")
        for h, ars in sorted(overlaps.items()):
            print(f"    HARPNUM {h}: NOAA_ARS={ars}")

    summarize_noaa_ars(fill_win, "raw_sharp_fill (gap days in 2014-08-15..2014-10-02)")

    # Fresh full JSOC drms query across the entire 2014-08-15..2014-10-02 window (weekly chunks)
    dc = drms.Client()
    week_bounds = [
        ("2014.08.15_00:00:00_TAI", "2014.08.25_00:00:00_TAI"),
        ("2014.08.25_00:00:00_TAI", "2014.09.04_00:00:00_TAI"),
        ("2014.09.04_00:00:00_TAI", "2014.09.14_00:00:00_TAI"),
        ("2014.09.14_00:00:00_TAI", "2014.09.24_00:00:00_TAI"),
        ("2014.09.24_00:00:00_TAI", "2014.10.03_00:01:00_TAI"),
    ]
    fresh_dfs = []
    for s0, s1 in week_bounds:
        q = dc.query(f"hmi.sharp_720s[][{s0}-{s1}]", key="T_REC,HARPNUM,NOAA_AR,NOAA_ARS")
        fresh_dfs.append(q)
    fresh_win = pd.concat(fresh_dfs, ignore_index=True)
    fresh_win["T_REC_UTC"] = tai_series_to_utc(fresh_win["T_REC"])
    fresh_win = fresh_win[(fresh_win["T_REC_UTC"] >= "2014-08-15") & (fresh_win["T_REC_UTC"] < "2014-10-03")].copy()
    summarize_noaa_ars(fresh_win, "Fresh full JSOC drms query (ALL days in 2014-08-15..2014-10-02)")


if __name__ == "__main__":
    main()
