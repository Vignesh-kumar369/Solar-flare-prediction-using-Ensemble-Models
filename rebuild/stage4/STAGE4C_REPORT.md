# Stage 4c Report — Paired Within-HARP AUC Differences & Clean First-Flare Table

**Input:** `stage4c_results.json` (log: `stage4c_analyze.log`; `2,000` HARP-bootstrap draws, `seed=0`)

## 1. All-Negatives Within-HARP Paired AUC Differences (29 Eligible HARPs)
| Comparison | Mean Diff | 95% HARP-Boot CI | Excludes 0 | HARP Wins |
|---|---:|---|---:|---:|
| `xgboost_minus_USFLUX` | +0.100 | [0.025, 0.182] | True | 18/29 |
| `brf_minus_USFLUX` | +0.079 | [-0.010, 0.168] | False | 20/29 |
| `xgb_no_lat_minus_USFLUX` | +0.104 | [0.029, 0.185] | True | 19/29 |
| `xgboost_minus_logreg` | +0.068 | [-0.000, 0.142] | False | 17/29 |
| `brf_minus_logreg` | +0.047 | [-0.033, 0.129] | False | 18/29 |

## 2. First-Flare Setting (20 HARPs; `hours_since_first` Dropped)
- *Excluded predictor (`hours_since_first`):* Degenerate by construction (AUC=1.000 on all 20 HARPs because every negative row T_REC < first_pos - 24h strictly precedes every positive row).

| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs AUC > 0.7 |
|---|---|---:|---:|
| `xgboost` | 0.751 [0.603, 0.879] | 0.917 | 14/20 (0.700) |
| `brf` | 0.766 [0.622, 0.900] | 0.948 | 14/20 (0.700) |
| `logreg_usflux_rvalue` | 0.767 [0.628, 0.899] | 0.962 | 14/20 (0.700) |
| `xgb_no_lat` | 0.745 [0.598, 0.876] | 0.904 | 14/20 (0.700) |
| `USFLUX` | 0.754 [0.622, 0.878] | 0.934 | 13/20 (0.650) |
| `prior_mx_flares` | 0.671 [0.611, 0.734] | 0.649 | 9/20 (0.450) |
