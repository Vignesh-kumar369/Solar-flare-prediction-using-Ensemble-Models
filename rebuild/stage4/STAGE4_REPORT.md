# Stage 4 Report — Protocol B Error, HARP & Flare-Event Analysis

**Input:** `stage4_results.json` (log: `stage4_analyze.log`; Test B: `343,573` rows, `7,280` pos, `336,293` neg across `29` flaring / `580` non-flaring HARPs)

## 1. False-Alarm Locations & HARP-Level Detection
- Negative row counts: non-flaring `304,634`; flaring before 1st pos `12,960`, between 1st & last pos `3,902`, after last pos `14,797`.

| Model | Non-Flaring FPR | Flaring Pre-1st FPR | Flaring Between FPR | Flaring Post-Last FPR | HARP Max ROC AUC | Flaring ≥1 / ≥10% (29) | Non-Flaring ≥1 / ≥10% (580) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `persistence` | 0.011 | 0.083 | 1.000 | 1.000 | 0.980* | 28 / 25 | 3 / 3 |
| `usflux_median` | 0.357 | 0.864 | 1.000 | 0.971 | 0.853* | 29 / 29 | 170 / 151 |
| `logreg_usflux_rvalue` | 0.051 | 0.395 | 0.992 | 0.650 | 0.982 | 28 / 26 | 30 / 25 |
| `xgboost` | 0.117 | 0.632 | 1.000 | 0.867 | 0.987 | 29 / 29 | 106 / 61 |
| `brf` | 0.055 | 0.453 | 1.000 | 0.603 | 0.987 | 29 / 27 | 45 / 25 |
| `xgb_plus_prior` | 0.127 | 0.665 | 1.000 | 0.954 | 0.988 | 29 / 29 | 115 / 70 |
| `xgb_no_lat` | 0.068 | 0.501 | 0.999 | 0.708 | 0.989 | 29 / 29 | 72 / 32 |

## 2. Additional Paired TSS Differences (2,000 HARP-Bootstrap Draws, Seed 0)
- `xgboost_minus_logreg`: `0.046` [95% CI: `-0.022`, `0.145`] (includes 0; `0` skipped)
- `brf_minus_logreg`: `0.049` [95% CI: `0.015`, `0.096`] (excludes 0; `0` skipped)
- `logreg_minus_persistence`: `0.212` [95% CI: `0.123`, `0.342`] (excludes 0; `0` skipped)
- `usflux_median_minus_persistence`: `0.025` [95% CI: `-0.094`, `0.198`] (includes 0; `0` skipped)
- `xgb_no_lat_minus_brf`: `0.006` [95% CI: `-0.013`, `0.036`] (includes 0; `0` skipped)

## 3–4. HARP-Equal-Weighted TSS & 2015 Flare-Event Metrics
- **2015 Flare Events:** `120` observable `(flare, HARP)` events with `>=1` usable row in `[T-24h, T)` (`130` total matched in 2015; `10` had `0` usable rows in window).

| Model | Mean Flaring Rec | Mean Non-Flaring FPR | HARP-Eq TSS [95% CI] | Event Hits (120) | Hit Rate [95% CI] | Median Earliest Lead (h) |
|---|---:|---:|---|---:|---|---:|
| `persistence` | 0.434 | 0.005 | 0.428 [0.296, 0.558] | 92/120 | 0.767 [0.603, 0.850] | 23.843 |
| `usflux_median` | 0.983 | 0.175 | 0.808 [0.776, 0.837] | 120/120 | 1.000 [1.000, 1.000] | 23.893 |
| `logreg_usflux_rvalue` | 0.763 | 0.020 | 0.743 [0.599, 0.865] | 110/120 | 0.917 [0.773, 0.994] | 23.876 |
| `xgboost` | 0.977 | 0.051 | 0.926 [0.874, 0.958] | 120/120 | 1.000 [1.000, 1.000] | 23.893 |
| `brf` | 0.834 | 0.022 | 0.812 [0.675, 0.925] | 116/120 | 0.967 [0.904, 1.000] | 23.868 |
| `xgb_plus_prior` | 0.975 | 0.056 | 0.919 [0.865, 0.952] | 120/120 | 1.000 [1.000, 1.000] | 23.893 |
| `xgb_no_lat` | 0.880 | 0.028 | 0.852 [0.723, 0.955] | 119/120 | 0.992 [0.966, 1.000] | 23.860 |

## 5–6. Figures & Methodological Notes
- **Figures:** `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage4\figures\harp_timelines.png`, `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage4\figures\roc_curves.png`, `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage4\figures\pr_curves.png`.
- **Calibration & Brier Score:** Brier score is intentionally omitted; class-weighted models (`scale_pos_weight`, balanced RF, `class_weight='balanced'`) produce uncalibrated scores whose Brier values are not comparable to hard-label (`0`/`1`) baselines.
- **Hard-Label ROC AUC (`*`):** ROC AUC on binary hard-label baselines (`persistence`, `usflux_median`) is not meaningful because only one non-trivial operating point exists.
