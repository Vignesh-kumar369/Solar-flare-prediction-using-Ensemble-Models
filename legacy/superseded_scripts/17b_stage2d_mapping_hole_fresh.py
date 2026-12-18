import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import drms
import pandas as pd
from astropy.time import Time

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")


def tai_series_to_utc(t_rec_series: pd.Series) -> pd.Series:
    u = t_rec_series.astype(str).unique()
    iso = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u]
    utc_s = pd.to_datetime(Time(iso, format="isot", scale="tai").utc.isot, format="ISO8601")
    return t_rec_series.astype(str).map(dict(zip(u, utc_s)))


def fetch_day_ars(day_str: str):
    dc = drms.Client()
    next_str = (pd.Timestamp(day_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q_str = f"hmi.sharp_720s[][{day_str.replace('-', '.')}_00:00:00_TAI-{next_str.replace('-', '.')}_00:01:00_TAI]"
    for attempt in range(3):
        try:
            q = dc.query(q_str, key="T_REC,HARPNUM,NOAA_AR,NOAA_ARS")
            if q is None or len(q) == 0:
                return day_str, pd.DataFrame(), None
            t_utc = tai_series_to_utc(q["T_REC"])
            q["T_REC_UTC"] = t_utc
            q = q[q["T_REC_UTC"].dt.strftime("%Y-%m-%d") == day_str].copy()
            return day_str, q, None
        except Exception as e:
            err = str(e)
            if attempt < 2:
                time.sleep((attempt + 1) * 3)
    return day_str, None, err


def main():
    days = pd.date_range("2014-08-15", "2014-10-02", freq="D").strftime("%Y-%m-%d").tolist()
    dfs = []
    errs = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_day_ars, d): d for d in days}
        for fut in as_completed(futs):
            d, q, err = fut.result()
            if err:
                errs.append((d, err))
            elif q is not None and len(q) > 0:
                dfs.append(q)

    print(f"Fresh daily JSOC drms queries (2014-08-15..2014-10-02): {len(days)} days, errors={len(errs)}")
    if errs:
        print("Errors:", errs)
        raise RuntimeError("Some days failed!")

    fresh = pd.concat(dfs, ignore_index=True)
    s = fresh["NOAA_ARS"].astype(str).str.strip()
    non_empty_mask = ~s.isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])
    harps_tot = fresh["HARPNUM"].nunique()
    harps_nonempty = fresh.loc[non_empty_mask, "HARPNUM"].nunique()
    print(f"Fresh JSOC (ALL days 2014-08-15..2014-10-02): rows={len(fresh)}, unique HARPs={harps_tot}, HARPs with non-empty NOAA_ARS={harps_nonempty}")

    nonempty_harps = sorted(fresh.loc[non_empty_mask, "HARPNUM"].unique().tolist())
    print(f"HARPs with non-empty NOAA_ARS: {nonempty_harps}")
    for h in nonempty_harps:
        vals = sorted(fresh.loc[(fresh["HARPNUM"] == h) & non_empty_mask, "NOAA_ARS"].astype(str).unique().tolist())
        print(f"  HARP {h}: NOAA_ARS={vals}")

    target_ars = set(range(12146, 12174))
    overlaps = {}
    for h, grp in fresh.loc[non_empty_mask].groupby("HARPNUM"):
        vals = set()
        for raw_v in grp["NOAA_ARS"].astype(str).unique():
            for tok in raw_v.split(","):
                tok = tok.strip()
                if tok.isdigit() and int(tok) > 0:
                    vals.add(int(tok))
        if vals & target_ars:
            overlaps[int(h)] = sorted(vals)
    print(f"HARPs overlapping ARs 12146..12173: {len(overlaps)}")
    for h, ars in sorted(overlaps.items()):
        print(f"  HARPNUM {h}: NOAA_ARS={ars}")

    # Quick diagnostic on control day 2014-01-13: why was labeled_dataset short by 373 rows vs JSOC?
    dc = drms.Client()
    q13 = dc.query("hmi.sharp_720s[][2014.01.13_00:00:00_TAI-2014.01.14_00:01:00_TAI]", key="T_REC,HARPNUM")
    q13["T_REC_UTC"] = tai_series_to_utc(q13["T_REC"])
    q13 = q13[q13["T_REC_UTC"].dt.strftime("%Y-%m-%d") == "2014-01-13"]
    lab = pd.read_parquet(LABELED_PATH, columns=["T_REC", "T_REC_TAI", "HARPNUM"])
    l13 = lab[lab["T_REC"].dt.strftime("%Y-%m-%d") == "2014-01-13"]
    k_j = set(zip(q13["HARPNUM"].astype(int), q13["T_REC"].astype(str)))
    k_l = set(zip(l13["HARPNUM"].astype(int), l13["T_REC_TAI"].astype(str)))
    miss = k_j - k_l
    miss_harps = sorted({h for h, _ in miss})
    present_harps = sorted(set(l13["HARPNUM"].astype(int)))
    print(f"\nControl day 2014-01-13 shortfall check: JSOC={len(k_j)}, labeled={len(k_l)}, missing={len(miss)}")
    print(f"  JSOC unique HARPs={len({h for h,_ in k_j})}, labeled unique HARPs={len(present_harps)}")
    print(f"  Missing keys from HARPs NOT in labeled on 2014-01-13: {sum(1 for h,_ in miss if h not in present_harps)} (HARPs={[h for h in miss_harps if h not in present_harps]})")
    print(f"  Missing keys from HARPs PRESENT in labeled on 2014-01-13: {sum(1 for h,_ in miss if h in present_harps)}")
    if miss:
        miss_times = sorted({t for _, t in miss})
        print(f"  Sample missing timestamps (first 5 / last 5): {miss_times[:5]} .. {miss_times[-5:]}")


if __name__ == "__main__":
    main()
