import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from astropy.utils.data import conf as astropy_conf
from sunpy.net import Fido, attrs as a

astropy_conf.remote_timeout = 90.0

OUT_DIR = r"c:\Users\uav18\Desktop\viki\ML Course\rebuild\raw_flare_2015"
os.makedirs(OUT_DIR, exist_ok=True)

START_DATE = "2015-01-01"
END_DATE = "2016-01-02"  # inclusive
MAX_RETRIES = 4
MAX_WORKERS = 4

days = pd.date_range(START_DATE, END_DATE, freq="D")
print(f"Downloading SWPC GOES flares for {len(days)} days ({START_DATE} through {END_DATE}) into {OUT_DIR}", flush=True)

print_lock = threading.Lock()


def fetch_one_day(day_ts: pd.Timestamp):
    day_str = day_ts.strftime("%Y-%m-%d")
    out_file = os.path.join(OUT_DIR, f"{day_str}.parquet")
    if os.path.exists(out_file):
        df_existing = pd.read_parquet(out_file)
        return day_str, "skipped_exists", len(df_existing), None

    start_str = day_ts.isoformat()
    end_str = (day_ts + pd.Timedelta(days=1)).isoformat()

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            flare_response = Fido.search(
                a.Time(start_str, end_str),
                a.hek.EventType("FL"),
                a.hek.FRM.Name == "SWPC",
            )
            if flare_response and len(flare_response[0]) > 0:
                flare_table = flare_response[0]
                keep_cols = [c for c in ["event_starttime", "fl_goescls", "ar_noaanum"] if c in flare_table.colnames]
                flare_table = flare_table[keep_cols]
                df = flare_table.to_pandas()

                for col in ["event_starttime", "fl_goescls", "ar_noaanum"]:
                    if col not in df.columns:
                        df[col] = pd.NA
                df = df[["event_starttime", "fl_goescls", "ar_noaanum"]].copy()
                df["event_starttime"] = pd.to_datetime(df["event_starttime"], errors="coerce")
                df["fl_goescls"] = df["fl_goescls"].astype("object")
                df["ar_noaanum"] = pd.to_numeric(df["ar_noaanum"], errors="coerce").fillna(0).astype("int32")
                df.to_parquet(out_file, index=False)
                return day_str, "written", len(df), None
            else:
                empty_df = pd.DataFrame({
                    "event_starttime": pd.Series(dtype="datetime64[ns]"),
                    "fl_goescls": pd.Series(dtype="object"),
                    "ar_noaanum": pd.Series(dtype="int32"),
                })
                empty_df.to_parquet(out_file, index=False)
                return day_str, "empty", 0, None
        except Exception as e:
            last_err = str(e)
            if attempt < MAX_RETRIES - 1:
                time.sleep((attempt + 1) * 5)

    return day_str, "failed", 0, last_err


t0 = time.time()
results = []
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    futs = {ex.submit(fetch_one_day, d): d for d in days}
    done_cnt = 0
    for fut in as_completed(futs):
        res = fut.result()
        results.append(res)
        done_cnt += 1
        day_str, status, nrows, err = res
        if status == "failed" or done_cnt % 30 == 0 or done_cnt == len(days):
            with print_lock:
                print(f"[{done_cnt}/{len(days)}] {day_str}: {status} (rows={nrows}, err={err})", flush=True)

results.sort(key=lambda x: x[0])
written = [r for r in results if r[1] == "written"]
empty = [r for r in results if r[1] == "empty"]
skipped = [r for r in results if r[1] == "skipped_exists"]
failed = [r for r in results if r[1] == "failed"]

total_rows = sum(r[2] for r in results)
print("\n=== SWPC 2015-2016 DOWNLOAD SUMMARY ===", flush=True)
print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)
print(f"Total target days: {len(days)}", flush=True)
print(f"Files written (non-empty): {len(written)}", flush=True)
print(f"Empty days (0 events, empty parquet written): {len(empty)}", flush=True)
print(f"Skipped (already existed): {len(skipped)}", flush=True)
print(f"Failures: {len(failed)}", flush=True)
print(f"Total flare rows across daily files: {total_rows}", flush=True)
if empty:
    print(f"Empty dates: {[r[0] for r in empty]}", flush=True)
if failed:
    print("Failed dates:", failed, flush=True)
    raise RuntimeError(f"{len(failed)} days failed to download!")
