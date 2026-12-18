import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from astropy.time import Time
from astropy.utils.data import conf as astropy_conf
from sunpy.net import attrs as a
from sunpy.net.jsoc import JSOCClient

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
OUT_DIR = os.path.join(BASE, "rebuild", "raw_sharp_fill")

EMAIL_FOR_JSOC = os.environ.get("JSOC_EMAIL", "")
MAX_RETRIES = 2  # initial attempt + up to 2 retries = 3 attempts max
MAX_WORKERS = 4

KEEP_KEYWORDS = [
    "T_REC", "HARPNUM", "NOAA_AR", "NOAA_ARS",
    "USFLUX", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "TOTUSJH",
    "TOTPOT", "MEANPOT", "TOTUSJZ", "SAVNCPP", "ABSNJZH", "AREA_ACR",
    "MEANJZH", "R_VALUE", "LAT_FWT", "MEANALP", "MEANSHR",
]


def tai_series_to_utc(t_rec_series: pd.Series) -> pd.Series:
    u = t_rec_series.astype(str).unique()
    iso = [s.replace(".", "-", 2).replace("_TAI", "").replace("_", "T") for s in u]
    utc_s = pd.to_datetime(Time(iso, format="isot", scale="tai").utc.isot, format="ISO8601")
    return t_rec_series.astype(str).map(dict(zip(u, utc_s)))


def fetch_utc_day(day_str: str):
    astropy_conf.remote_timeout = 90.0
    out_file = os.path.join(OUT_DIR, f"{day_str}.parquet")
    if os.path.exists(out_file):
        df_ex = pd.read_parquet(out_file, columns=["T_REC", "HARPNUM"])
        return day_str, "skipped_exists", len(df_ex), None

    start_str = f"{day_str}T00:00:00"
    end_str = (pd.Timestamp(day_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:01:00")

    last_err = None
    client = JSOCClient()
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.search(
                a.Time(start_str, end_str),
                a.jsoc.Series("hmi.sharp_720s"),
                a.jsoc.Notify(EMAIL_FOR_JSOC),
            )
            if len(resp) == 0:
                empty_df = pd.DataFrame(columns=KEEP_KEYWORDS)
                empty_df.to_parquet(out_file, index=False)
                return day_str, "empty", 0, None

            raw_df = resp.to_pandas()
            cols = [c for c in KEEP_KEYWORDS if c in raw_df.columns]
            sub = raw_df[cols].copy()
            t_utc = tai_series_to_utc(sub["T_REC"])
            sub = sub[t_utc.dt.strftime("%Y-%m-%d") == day_str].reset_index(drop=True)
            if len(sub) == 0:
                raise RuntimeError(f"JSOC returned {len(raw_df)} rows ({raw_df['T_REC'].min()}..{raw_df['T_REC'].max()}), 0 in UTC {day_str}")
            sub.to_parquet(out_file, index=False)
            return day_str, "written", len(sub), None
        except Exception as e:
            last_err = str(e)
            if attempt < MAX_RETRIES:
                time.sleep((attempt + 1) * 10)

    return day_str, "failed", 0, last_err


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lab = pd.read_parquet(LABELED_PATH, columns=["T_REC"])
    lab["utc_date"] = lab["T_REC"].dt.strftime("%Y-%m-%d")
    day_counts = lab.groupby("utc_date").size()
    all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    target_days = sorted([d for d in all_days if day_counts.get(d, 0) <= 50])
    assert len(target_days) == 175 and "2015-01-06" in target_days

    print(f"Downloading {len(target_days)} gap days into {OUT_DIR} (ProcessPool max_workers={MAX_WORKERS}, max_retries={MAX_RETRIES})", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_utc_day, d): d for d in target_days}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            d, st, n, err = res
            if st == "failed" or done % 15 == 0 or done == len(target_days):
                print(f"[{done}/{len(target_days)}] {d}: {st} (rows={n}, err={err})", flush=True)

    results.sort(key=lambda x: x[0])
    written = [r for r in results if r[1] == "written"]
    empty = [r for r in results if r[1] == "empty"]
    skipped = [r for r in results if r[1] == "skipped_exists"]
    failed = [r for r in results if r[1] == "failed"]

    print("\n=== STAGE 2D JSOC DOWNLOAD SUMMARY ===", flush=True)
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)
    print(f"Total target days: {len(target_days)}", flush=True)
    print(f"Written (non-empty): {len(written)}", flush=True)
    print(f"Empty (0 records):   {len(empty)}", flush=True)
    print(f"Skipped (existing):  {len(skipped)}", flush=True)
    print(f"Failed:              {len(failed)}", flush=True)
    print(f"Total rows across files: {sum(r[2] for r in results)}", flush=True)
    if empty:
        print("Empty days:", [r[0] for r in empty], flush=True)
    if failed:
        print("Failed days:", failed, flush=True)


if __name__ == "__main__":
    main()
