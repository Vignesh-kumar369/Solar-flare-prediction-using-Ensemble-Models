import os
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LABELED_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
OUT_CSV = os.path.join(BASE, "rebuild", "reference", "excluded_windows.csv")

df = pd.read_parquet(LABELED_PATH, columns=["T_REC", "HARPNUM", "NOAA_AR", "flare"])

windows = [
    {
        "window_id": "jsoc_noaa_map_blackout_full",
        "start_utc": "2014-08-15 00:00:00",
        "end_utc": "2014-09-25 08:23:25",
        "kind": "unmapped_jsoc_noaa_ar",
        "reason": "100% JSOC NOAA-AR mapping blackout (0 mapped HARPs; ARs 12135-12176 missing from all_harps_with_noaa_ars and SHARP NOAA_AR=0)",
    },
    {
        "window_id": "jsoc_noaa_map_blackout_tail",
        "start_utc": "2014-09-25 08:35:25",
        "end_utc": "2014-10-02 23:59:59",
        "kind": "partial_unmapped_jsoc_noaa_ar",
        "reason": "Partial blackout tail: ARs 12177+ mapped, while flare-producing ARs 12172 and 12173 remain unmapped (4 M-flares including M7.3)",
    },
    {
        "window_id": "sharp_zero_rows_2014_08_24",
        "start_utc": "2014-08-24 00:00:00",
        "end_utc": "2014-08-24 23:59:59",
        "kind": "missing_sharp_data",
        "reason": "0 SHARP rows in UTC (0 rows on 2014-08-25 TAI) in raw_sharp_data_parquet_new",
    },
    {
        "window_id": "sharp_zero_rows_2014_09_03",
        "start_utc": "2014-09-03 00:00:00",
        "end_utc": "2014-09-03 23:59:59",
        "kind": "missing_sharp_data",
        "reason": "0 SHARP rows in UTC (0 rows on 2014-09-04 TAI) in raw_sharp_data_parquet_new",
    },
    {
        "window_id": "sharp_zero_rows_2014_09_14",
        "start_utc": "2014-09-14 00:00:00",
        "end_utc": "2014-09-14 23:59:59",
        "kind": "missing_sharp_data",
        "reason": "0 SHARP rows in UTC (0 rows on 2014-09-15 TAI) in raw_sharp_data_parquet_new",
    },
    {
        "window_id": "sharp_zero_rows_2014_09_19",
        "start_utc": "2014-09-19 00:00:00",
        "end_utc": "2014-09-19 23:59:59",
        "kind": "missing_sharp_data",
        "reason": "0 SHARP rows in UTC (0 rows on 2014-09-20 TAI) in raw_sharp_data_parquet_new",
    },
]

rows = []
for w in windows:
    t0 = pd.Timestamp(w["start_utc"])
    t1 = pd.Timestamp(w["end_utc"])
    m = (df["T_REC"] >= t0) & (df["T_REC"] <= t1)
    w_out = dict(w)
    w_out["sharp_rows_affected"] = int(m.sum())
    w_out["positive_rows_in_window"] = int(df.loc[m, "flare"].sum())
    rows.append(w_out)

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT_CSV, index=False)
print(f"Wrote {OUT_CSV}")
print(out_df[["window_id", "start_utc", "end_utc", "kind", "sharp_rows_affected", "positive_rows_in_window"]].to_string(index=False))

# Check combined exclusion [2014-08-15 00:00:00, 2014-10-02 23:59:59] vs full blackout only
m_full = (df["T_REC"] >= pd.Timestamp("2014-08-15 00:00:00")) & (df["T_REC"] <= pd.Timestamp("2014-09-25 08:23:25"))
m_both = (df["T_REC"] >= pd.Timestamp("2014-08-15 00:00:00")) & (df["T_REC"] <= pd.Timestamp("2014-10-02 23:59:59"))
print(f"\nCombined stats:")
print(f"  Full blackout [2014-08-15..2014-09-25 08:23:25]: {int(m_full.sum())} rows, {int(df.loc[m_full, 'flare'].sum())} positives")
print(f"  Full + tail   [2014-08-15..2014-10-02 23:59:59]: {int(m_both.sum())} rows, {int(df.loc[m_both, 'flare'].sum())} positives")
