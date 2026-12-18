import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import drms
import pandas as pd
from astropy.time import Time
from astropy.utils.data import conf as astropy_conf
from sunpy.net import attrs as a
from sunpy.net.jsoc import JSOCClient

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
FILL_DIR = os.path.join(BASE, "rebuild", "raw_sharp_fill")
MANIFEST_PATH = os.path.join(BASE, "rebuild", "logs", "stage2e_manifest.csv")

EMAIL_FOR_JSOC = os.environ.get("JSOC_EMAIL", "")
MAX_RETRIES = 2  # initial attempt + up to 2 retries = 3 attempts max
MAX_WORKERS = 12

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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def drms_count_utc_day(dc: drms.Client, day_str: str) -> int:
    next_str = (pd.Timestamp(day_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q_str = f"hmi.sharp_720s[][{day_str.replace('-', '.')}_00:00:00_TAI-{next_str.replace('-', '.')}_00:01:00_TAI]"
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            res = dc.query(q_str, key="T_REC")
            if res is None or len(res) == 0:
                return 0
            t_utc = tai_series_to_utc(res["T_REC"])
            return int((t_utc.dt.strftime("%Y-%m-%d") == day_str).sum())
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep((attempt + 1) * 5)
    raise RuntimeError(f"drms count failed: {last_err}")


def process_day(day_str: str):
    astropy_conf.remote_timeout = 90.0
    out_file = os.path.join(FILL_DIR, f"{day_str}.parquet")
    already_existed = os.path.exists(out_file)

    start_str = f"{day_str}T00:00:00"
    end_str = (pd.Timestamp(day_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:01:00")

    dc = drms.Client()

    if not already_existed:
        client = JSOCClient()
        last_err = None
        downloaded_ok = False
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = client.search(
                    a.Time(start_str, end_str),
                    a.jsoc.Series("hmi.sharp_720s"),
                    a.jsoc.Notify(EMAIL_FOR_JSOC),
                )
                if len(resp) == 0:
                    raise RuntimeError("JSOC search returned 0 records")

                raw_df = resp.to_pandas()
                cols = [c for c in KEEP_KEYWORDS if c in raw_df.columns]
                sub = raw_df[cols].copy()
                t_utc = tai_series_to_utc(sub["T_REC"])
                sub = sub[t_utc.dt.strftime("%Y-%m-%d") == day_str].reset_index(drop=True)
                if len(sub) == 0:
                    raise RuntimeError(
                        f"JSOC returned {len(raw_df)} rows ({raw_df['T_REC'].min()}..{raw_df['T_REC'].max()}), 0 in UTC {day_str}"
                    )
                tmp_file = f"{out_file}.tmp.{os.getpid()}"
                sub.to_parquet(tmp_file, index=False)
                os.replace(tmp_file, out_file)
                downloaded_ok = True
                break
            except Exception as e:
                last_err = str(e)
                if attempt < MAX_RETRIES:
                    time.sleep((attempt + 1) * 10)

        if not downloaded_ok:
            return {
                "day": day_str,
                "source": "new_download",
                "status": "download_failed",
                "rows": 0,
                "jsoc_count": -1,
                "min_utc": "",
                "max_utc": "",
                "utc_bounds_ok": False,
                "count_match_ok": False,
                "sha256": "",
                "error": last_err,
            }

    # Validate file (both pre-existing and newly downloaded)
    try:
        df_check = pd.read_parquet(out_file, columns=["T_REC", "HARPNUM"])
        n_rows = int(len(df_check))
        if n_rows == 0:
            return {
                "day": day_str,
                "source": "preexisting" if already_existed else "new_download",
                "status": "validation_failed",
                "rows": 0,
                "jsoc_count": -1,
                "min_utc": "",
                "max_utc": "",
                "utc_bounds_ok": False,
                "count_match_ok": False,
                "sha256": sha256_file(out_file),
                "error": "0 rows in file",
            }
        t_utc = tai_series_to_utc(df_check["T_REC"])
        min_utc = t_utc.min()
        max_utc = t_utc.max()
        utc_bounds_ok = (min_utc.strftime("%Y-%m-%d") == day_str) and (max_utc.strftime("%Y-%m-%d") == day_str)
        jsoc_cnt = drms_count_utc_day(dc, day_str)
        count_match_ok = (n_rows == jsoc_cnt)
        sh = sha256_file(out_file)
        ok = utc_bounds_ok and count_match_ok
        err_parts = []
        if not utc_bounds_ok:
            err_parts.append(f"UTC bounds {min_utc}..{max_utc} != {day_str}")
        if not count_match_ok:
            err_parts.append(f"row count {n_rows} != jsoc_count {jsoc_cnt}")
        return {
            "day": day_str,
            "source": "preexisting" if already_existed else "new_download",
            "status": "ok" if ok else "validation_failed",
            "rows": n_rows,
            "jsoc_count": jsoc_cnt,
            "min_utc": str(min_utc),
            "max_utc": str(max_utc),
            "utc_bounds_ok": utc_bounds_ok,
            "count_match_ok": count_match_ok,
            "sha256": sh,
            "error": "; ".join(err_parts),
        }
    except Exception as e:
        return {
            "day": day_str,
            "source": "preexisting" if already_existed else "new_download",
            "status": "validation_failed",
            "rows": 0,
            "jsoc_count": -1,
            "min_utc": "",
            "max_utc": "",
            "utc_bounds_ok": False,
            "count_match_ok": False,
            "sha256": sha256_file(out_file) if os.path.exists(out_file) else "",
            "error": str(e),
        }


def main():
    os.makedirs(FILL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)

    all_days = pd.date_range("2014-01-01", "2015-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    existing_days = {
        fn.replace(".parquet", "")
        for fn in os.listdir(FILL_DIR)
        if fn.endswith(".parquet")
    }
    remaining_days = sorted(set(all_days) - existing_days)
    print(f"Total 2014-2015 UTC days: {len(all_days)} | Pre-existing in raw_sharp_fill: {len(existing_days)} | To download: {len(remaining_days)}", flush=True)
    print(f"Workers={MAX_WORKERS}, max_retries={MAX_RETRIES}, manifest={MANIFEST_PATH}", flush=True)

    t0 = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_day, d): d for d in all_days}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done += 1
            if rec["status"] != "ok" or done % 25 == 0 or done == len(all_days):
                print(
                    f"[{done}/{len(all_days)}] {rec['day']} ({rec['source']}): {rec['status']} "
                    f"rows={rec['rows']} jsoc={rec['jsoc_count']} err={rec['error']}",
                    flush=True,
                )

    man = pd.DataFrame(records).sort_values("day").reset_index(drop=True)

    # Check SHA-256 uniqueness across all files that have a hash
    nonempty_sh = man[man["sha256"] != ""]["sha256"]
    dup_hashes = set(nonempty_sh[nonempty_sh.duplicated(keep=False)].tolist())
    man["sha256_unique"] = man["sha256"].apply(lambda s: (s != "") and (s not in dup_hashes))
    man["validation_passed"] = (
        (man["status"] == "ok") & man["utc_bounds_ok"] & man["count_match_ok"] & man["sha256_unique"]
    )
    # Flag any day that failed SHA-256 uniqueness
    bad_hash_mask = (man["status"] == "ok") & (~man["sha256_unique"])
    man.loc[bad_hash_mask, "status"] = "validation_failed"
    man.loc[bad_hash_mask, "error"] = man.loc[bad_hash_mask, "error"].apply(
        lambda s: (s + "; duplicate sha256").strip("; ")
    )

    man.to_csv(MANIFEST_PATH, index=False)

    new_dl = man[man["source"] == "new_download"]
    new_counted_dl = new_dl[new_dl["validation_passed"]]
    dl_failed = man[man["status"] == "download_failed"]
    val_failed = man[(man["status"] == "validation_failed") | ((man["source"] == "preexisting") & (~man["validation_passed"]))]

    print("\n=== STAGE 2E MANIFEST SUMMARY ===", flush=True)
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)
    print(f"Total days in scope: {len(man)}", flush=True)
    print(f"Pre-existing days validated OK: {int(((man['source']=='preexisting') & man['validation_passed']).sum())} / {int((man['source']=='preexisting').sum())}", flush=True)
    print(f"New days targeted: {len(new_dl)} | Counted as downloaded (validation_passed=True): {len(new_counted_dl)}", flush=True)
    print(f"All days passing validation (preexisting + new): {int(man['validation_passed'].sum())} / {len(man)}", flush=True)
    print(f"Download failures: {len(dl_failed)}", flush=True)
    print(f"Validation failures: {len(val_failed)}", flush=True)
    print(f"Duplicate SHA-256 groups: {len(dup_hashes)}", flush=True)
    print(f"Total rows (validated files): {int(man.loc[man['validation_passed'], 'rows'].sum())}", flush=True)

    if not dl_failed.empty:
        print("\nDownload failed days:")
        print(dl_failed[["day", "error"]].to_string(index=False))
    if not val_failed.empty:
        print("\nValidation failed days:")
        print(val_failed[["day", "source", "rows", "jsoc_count", "sha256_unique", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
