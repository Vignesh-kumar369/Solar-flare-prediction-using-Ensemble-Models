# Stage 5 Report — AR-Restricted Protocol B Evaluation (`has_ar == True`)

**Input:** `stage5_results.json` (log: `stage5_analyze.log`; `2,000` HARP-bootstrap draws, `seed=0`, stored thresholds unchanged)

## 1. Train & Test Breakdown by `has_ar`
| Split | Subset | HARPs (Flaring / Non-Flaring) | Rows | Positives | Negatives |
|---|---|---|---:|---:|---:|
| Train B | `has_ar=True` | 196 (41 / 155) | 208,970 | 11,466 | 197,504 |
| Train B | `has_ar=False` | 393 (0 / 393) | 149,165 | 0 | 149,165 |
| Test B | `has_ar=True` | 189 (29 / 160) | 188,640 | 7,280 | 181,360 |
| Test B | `has_ar=False` | 420 (0 / 420) | 154,933 | 0 | 154,933 |

## 2–3. Test FPR by AR Status & Re-Evaluation on `has_ar=True` (`188,640` rows, `7,280` pos, prev `3.859%`, `29` fl / `160` non-fl; `0` boot skipped)
| Model (Thr) | FPR (`noAR` / `AR` [95% CI]) | AR-Only TSS [95% CI] | ΔTSS vs Full [95% CI] | Recall [95% CI] | Prec [95% CI] | HARP Max AUC (`AR`) |
|---|---:|---|---|---|---:|---:|
| `persistence` (hard) | 0.000 / 0.128 [0.083, 0.179] | 0.494 [0.319, 0.621] | -0.059 [-0.084, -0.038] | 0.622 [0.447, 0.735] | 0.164 [0.086, 0.257] | 0.973* |
| `usflux_median` (hard) | 0.107 / 0.671 [0.619, 0.721] | 0.318 [0.268, 0.370] | -0.260 [-0.300, -0.223] | 0.989 [0.977, 0.997] | 0.056 [0.034, 0.081] | 0.616* |
| `logreg_usflux_rvalue` (0.50) | 0.000 / 0.188 [0.140, 0.241] | 0.678 [0.570, 0.756] | -0.087 [-0.113, -0.063] | 0.866 [0.758, 0.937] | 0.156 [0.097, 0.222] | 0.933 |
| `xgboost` (0.25) | 0.009 / 0.326 [0.268, 0.388] | 0.665 [0.601, 0.724] | -0.146 [-0.179, -0.119] | 0.991 [0.967, 1.000] | 0.109 [0.071, 0.152] | 0.955 |
| `brf` (0.49) | 0.000 / 0.196 [0.147, 0.248] | 0.724 [0.635, 0.791] | -0.090 [-0.116, -0.067] | 0.920 [0.827, 0.973] | 0.159 [0.101, 0.223] | 0.954 |
| `xgb_plus_prior` (0.21) | 0.009 / 0.353 [0.296, 0.416] | 0.637 [0.573, 0.698] | -0.158 [-0.193, -0.129] | 0.990 [0.966, 1.000] | 0.101 [0.065, 0.142] | 0.958 |
| `xgb_no_lat` (0.42) | 0.001 / 0.228 [0.177, 0.284] | 0.716 [0.631, 0.785] | -0.104 [-0.133, -0.079] | 0.944 [0.866, 0.989] | 0.143 [0.091, 0.200] | 0.959 |

## 3b. Paired TSS Differences (`has_ar=True` vs. Full Test Set; `0` Skipped)
| Comparison | AR-Only Diff [95% CI] | Full Diff | Δ(AR - Full) [95% Coupled CI] |
|---|---|---|---|
| `xgboost_minus_persistence` | +0.170 [+0.046, +0.353] | +0.258 | -0.087 [-0.115, -0.063] |
| `brf_minus_persistence` | +0.229 [+0.125, +0.372] | +0.261 | -0.031 [-0.054, -0.009] |
| `xgboost_minus_brf` | -0.059 [-0.109, +0.020] | -0.003 | -0.056 [-0.070, -0.043] |
| `xgboost_minus_logreg` | -0.014 [-0.080, +0.090] | +0.046 | -0.060 [-0.073, -0.047] |

## 4. Within-HARP All-Negatives AUC (`has_ar=True`, 29/29 Flaring HARPs)
| Model | Mean AUC [95% HARP CI] | Median AUC | HARPs > 0.7 |
|---|---|---:|---:|
| `xgboost` | 0.731 [0.643, 0.806] | 0.775 | 20/29 (0.690) |
| `brf` | 0.711 [0.619, 0.793] | 0.786 | 18/29 (0.621) |
| `logreg_usflux_rvalue` | 0.664 [0.558, 0.757] | 0.702 | 15/29 (0.517) |
| `xgb_no_lat` | 0.735 [0.648, 0.811] | 0.786 | 19/29 (0.655) |

*Note: `*` marks hard-label baselines whose HARP-level ROC AUC is not meaningful. All 29 flaring Test B HARPs have `has_ar=True`.*
