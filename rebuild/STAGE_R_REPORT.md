# Stage R Report — Full JSOC Rebuild (`2014–2015`)

**Deliverables**
- Labeled dataset: `./rebuild/labeled_dataset_full.parquet` (`1,122,425` rows, `94,610,152` bytes)
- Features dataset: `./rebuild/features_dataset_full.parquet` (`761,063` rows × `65` columns, `257,293,422` bytes)
- Exclusion windows: `./rebuild/reference/excluded_windows_full.csv` (`2` windows, `77,618` rows)

**Scripts & Logs**
- `20_stageR_load_map_label.py` → `rebuild/logs/20_stageR_load_map_label.log`
- `21a_inspect_tail_bands.py` → `rebuild/logs/21a_inspect_tail_bands.log`
- `21_stageR_clean_features_verify.py` → `rebuild/logs/21_stageR_clean_features_verify.log`, `rebuild/logs/21b_delta_extremes.log`

---

## 1. Load, Leap-Second Boundary & Containment (`20_stageR_load_map_label.log`)
- **Full load (`raw_sharp_fill/`, `730` files):** `1,122,425` rows, `1,437` unique `HARPNUM`s (`2014-01-01 00:11:25` to `2015-12-31 23:59:24 UTC`); `0` cross-file `(HARPNUM, T_REC_TAI)` duplicates.
- **TAI → UTC conversion (`astropy`):** `35 s` for `901,166` rows (`< 2015-07-01 UTC`); `36 s` for `221,259` rows (`>= 2015-07-01 UTC`). **`13` rows** lie within `60 s` of `2015-07-01 00:00:00 UTC` (all at `2015.07.01_00:00:00_TAI` = `2015-06-30 23:59:25 UTC`).
- **Containment vs. `labeled_dataset.parquet` (`686,012` keys):** **`0` missing keys**; **`0 / 686,012` differing in any of the 17 base features** (max finite abs diff = `0.000e+00`).

## 2. Union AR Map, Labels & Brute-Force Verification (`20_stageR_load_map_label.log`)
- **Union map:** JSOC file (`3,624` pairs, `2,650` HARPs) + `NOAA_AR` adds **`1`** pair (`(4280, 12094)`) + `NOAA_ARS` adds **`1`** pair (`(4280, 12094)`) → `3,625` pairs (`2,651` HARPs). Label differences vs. JSOC-only file: **`0`** (`flare`) and **`0`** (`classification`).
- **Labels (`labeled_dataset_full.parquet`):** `1,122,425` rows, **`22,239` positives (`1.981%`)** (`M=20,439`, `X=1,800`, `C=96,157`, `B=20,934`, `Non-flare=983,095`), `1,437` HARPs, **`73` flaring HARPs**.
- **Brute-force checks (plain loop):**
  - `2,000` random records (seed 42): **`0` mismatches**
  - `500` positive records (seed 42): **`0` mismatches**
  - `500` window-edge records `≤5 min` (from `5,648` AR-matched edge rows, seed 42): **`0` mismatches**

## 3. Re-Derived Exclusion Windows & Unmatched Flares (`20_stageR_load_map_label.log`)
- **Windows (`excluded_windows_full.csv`, 4 obsolete zero-row-day entries dropped):**
  - `jsoc_noaa_map_blackout_full`: `2014-08-15 10:59:26` to `2014-09-24 16:59:24 UTC` (`62,002` rows, `0` pos)
  - `jsoc_noaa_map_blackout_tail`: `2014-09-24 16:59:25` to `2014-10-02 23:59:59 UTC` (`15,616` rows, `0` pos)
  - **Combined:** **`77,618` rows**, **`0` positives**.
- **M/X flares (`357` total, `321` with `≥1` positive SHARP record, `36` unmatched):**
  - `ar_noaanum == 0`: **`17`** | inside exclusion window: **`18`** | elsewhere: **`1`** (`2015-04-23 09:18:00 M1.1`, AR `12322`).
- **Positives per month (UTC, `labeled_dataset_full.parquet`):**
  - `2014-01`: `1,739/50,617` (`3.436%`) | `2014-02`: `2,250/43,628` (`5.157%`) | `2014-03`: `1,789/51,670` (`3.462%`) | `2014-04`: `478/59,689` (`0.801%`) | `2014-05`: `515/50,069` (`1.029%`) | `2014-06`: `1,422/43,855` (`3.243%`) | `2014-07`: `496/43,357` (`1.144%`) | `2014-08`: `89/43,321` (`0.205%`) | `2014-09`: `0/51,971` (`0.000%`) | `2014-10`: `1,704/51,910` (`3.283%`) | `2014-11`: `1,052/53,675` (`1.960%`) | `2014-12`: `1,617/57,192` (`2.827%`)
  - `2015-01`: `1,228/52,951` (`2.319%`) | `2015-02`: `360/52,168` (`0.690%`) | `2015-03`: `1,272/56,050` (`2.269%`) | `2015-04`: `715/50,246` (`1.423%`) | `2015-05`: `375/49,509` (`0.757%`) | `2015-06`: `1,179/39,288` (`3.001%`) | `2015-07`: `300/42,358` (`0.708%`) | `2015-08`: `856/42,183` (`2.029%`) | `2015-09`: `1,158/32,679` (`3.544%`) | `2015-10`: `702/32,925` (`2.132%`) | `2015-11`: `403/33,590` (`1.200%`) | `2015-12`: `540/37,524` (`1.439%`)

## 4. Two-Pass Cleaning & Assertions (`21a_inspect_tail_bands.log`, `21_stageR_clean_features_verify.log`)
- **Tail audit (`21a_inspect_tail_bands.log`):** `12` features have `0` rows in `(5x, 20x]` and `11` have `0` in `(20x, 1000x]`. No feature has legitimate-looking data above `20x p99.9(|v|)` (all `7` occurrences across `TOTUSJH, TOTUSJZ, SAVNCPP, ABSNJZH, MEANALP` are `26x–925x` spikes; `MEANJZH` has `0` rows in `(20x, 1000x]`), so Pass A uses `20x p99.9(|v|)` for all 17 features.
- **Two-pass cleaning (`21_stageR_clean_features_verify.log`):** Blanked only flagged features (`215,965` rows had `≥1` flagged feature incl. `~214.5k` JSOC `USFLUX=0` `NaN`s, `983` positives; **`86` rows** had `≥1` newly flagged `inf`/Pass A/Pass B feature, `1` positive).
  - Newly flagged (`inf` / Pass A `>20x` / Pass B `>20x nbr_med`): `TOTUSJH` `42` (`5/35/2`), `MEANPOT` `2` (`0/0/2`), `TOTUSJZ` `42` (`17/24/1`), `SAVNCPP` `42` (`18/24/0`), `ABSNJZH` `42` (`5/36/1`), `MEANJZH` `51` (`5/37/9`, + `214,506` `NaN`), `MEANALP` `37` (`0/2/35`, + `214,508` `NaN`); all other `10` features had `0` `inf`/Pass A/Pass B flags (`USFLUX 0`, `TOTPOT 0`, `R_VALUE 1 NaN`, `AREA_ACR 210,515 NaN`, `LAT_FWT 211,696 NaN`, `MEANGAM/GBT/GBZ/GBH/MEANSHR` `214,501–215,372 NaN`).
  - **Assertions:** Caught all `39` Stage 2c rows, all `5` `20x–1000x` entries, `HARP 4638 2014.10.01_18:24:00`, all `20c` escaping rows (`TOTUSJH 4, TOTUSJZ 1, SAVNCPP 1, ABSNJZH 4, MEANJZH 14`), and both `NaN`-surrounded `MEANJZH` spikes. Post-cleaning `max|v|/p99.9(|v|)` `< 10` for all `17` features (`1.05` `R_VALUE` to `9.90` `MEANALP`).

## 5. Features, Interval Distribution, Verification & Lineage (`20_stageR`, `21_stageR`, `21b_delta_extremes.log`)
- **Interval distribution (`1,120,988` intervals, `20_stageR_load_map_label.log`):** `12 min`: **`99.458%`** (`1,114,909`) | `24 min`: `0.199%` (`2,232`) | `36–60 min`: `0.176%` (`1,970`) | `1–6 h`: `0.160%` (`1,792`) | `> 6 h`: **`0.008%`** (`85`).
- **55-feature NaN drops (`21_stageR_clean_features_verify.log`):**
  - All rows (`1,122,425` → `761,063`): dropped `361,362` (`3,255` pos lost; `73` → `71` flaring HARPs): source `NaN`/blank at `T`: `215,965` (`983` pos); first 12h: `694` (`108` pos); data gaps `>6m`: `51,540` (`1,372` pos); lookback source `NaN`/blank: `93,163` (`792` pos).
  - `excluded_label_window == False` (`1,044,807` → `713,269`): dropped `331,538` (`3,255` pos lost): `201,236` + `694` + `42,350` + `87,258`.
- **Delta extremes (`21_stageR_clean_features_verify.log`, `21b_delta_extremes.log`):** `max|d|/p99.9(|d|)` ranges from `1.18` (`R_VALUE_d12h`) to `46.45` (`TOTUSJZ_d6h`, `HARP 4817` `2014.11.24_01:36` with `val_T=8.85e13`, `val_T-6h=9.52e14`); all `36` delta top-10 source pairs are clean finite physical/instrument values (`<= 9.52e14` for `TOTUSJZ`).
- **Checks (`21_stageR_clean_features_verify.log`):**
  - Regression vs. `final_arsenal_300_features_OPTIMIZED_updated.parquet`: `535,142` common keys; on `365,921` `exact_both` rows, **`365,921 / 365,921` match** (`max_abs(f32 cast)=0.000e+00`, `max_rel=5.960e-08`).
  - Brute-force delta checks (seed 42): `1,000` random records: **`0` mismatches**; `200` within `12h` after a gap (pool `126,082`): **`0` mismatches**.
- **46 new HARPs contribution:** `7,864` rows in `labeled_dataset_full` (`0` positives, `0` flaring HARPs); `469` rows / `16` HARPs in `features_dataset_full` (`0` positives); `463` rows / `15` HARPs in usable (`0` positives).

| Stage | Rows | Positives | HARPs | Flaring HARPs |
|---|---:|---:|---:|---:|
| `raw` (`raw_sharp_fill`) | 1,122,425 | 22,239 | 1,437 | 73 |
| `labeled` (`labeled_dataset_full`) | 1,122,425 | 22,239 | 1,437 | 73 |
| `excluded` (in `labeled`) | 77,618 | 0 | 108 | 0 |
| `excluded` (in `features`) | 47,794 | 0 | 93 | 0 |
| `features` (`features_dataset_full`) | 761,063 | 18,984 | 1,277 | 71 |
| `usable` (`!excluded` in `features`) | 713,269 | 18,984 | 1,203 | 71 |

**Status:** Stage R complete. Waiting for your instruction before starting Stage 3.
