# Stage 6 Report — Consolidated Protocol B Comparison (All Rows & `has_ar == True`)

**Input:** `stage6_results.json` (log: `stage6_analyze.log`; `2,000` HARP-bootstrap draws, `seed=0`). **Disjoint AR Check:** Train ARs `278`, Test ARs `215`, Overlap `0`.
**Tuned USFLUX Baseline:** `197` training quantiles (`0.01..0.99`), selected quantile `0.810`, threshold `1.556e+22` (train TSS `0.709`).

## Population A: All Test Rows
- **Sample:** `343,573` rows, `7,280` pos, `336,293` neg (prev `2.119%`), `609` HARPs (`29` flaring / `580` non-flaring); bootstrap: `2000` draws, `0` skipped.

### Model Metrics (Point Estimate [95% HARP-Bootstrap Percentile CI])
| Model | Thr | TSS [95% CI] | Recall [95% CI] | FPR [95% CI] | Precision [95% CI] |
|---|---:|---|---|---|---|
| `persistence` | N/A | 0.553 [0.381, 0.671] | 0.622 [0.451, 0.734] | 0.069 [0.044, 0.097] | 0.164 [0.087, 0.258] |
| `usflux_median` | N/A | 0.578 [0.531, 0.625] | 0.989 [0.979, 0.997] | 0.411 [0.365, 0.457] | 0.049 [0.030, 0.072] |
| `usflux_tuned` | 1.556e+22 | 0.754 [0.651, 0.824] | 0.874 [0.773, 0.941] | 0.120 [0.088, 0.152] | 0.136 [0.084, 0.194] |
| `logreg_usflux_rvalue` | 0.50 | 0.765 [0.658, 0.837] | 0.866 [0.757, 0.936] | 0.102 [0.073, 0.131] | 0.156 [0.099, 0.219] |
| `xgboost` | 0.25 | 0.811 [0.766, 0.850] | 0.991 [0.968, 1.000] | 0.180 [0.144, 0.217] | 0.107 [0.069, 0.149] |
| `brf` | 0.49 | 0.814 [0.726, 0.874] | 0.920 [0.834, 0.975] | 0.106 [0.077, 0.135] | 0.159 [0.103, 0.223] |
| `xgb_plus_prior` | 0.21 | 0.796 [0.750, 0.836] | 0.990 [0.966, 1.000] | 0.194 [0.157, 0.233] | 0.099 [0.063, 0.140] |
| `xgb_no_lat` | 0.42 | 0.820 [0.742, 0.877] | 0.944 [0.869, 0.990] | 0.123 [0.092, 0.156] | 0.142 [0.090, 0.200] |

### Paired TSS Differences (Point Difference [95% HARP-Bootstrap Percentile CI])
| Comparison | Point Diff | 95% CI | Excludes 0 |
|---|---:|---|---:|
| `xgboost_minus_persistence` | +0.258 | [+0.145, +0.430] | True |
| `brf_minus_persistence` | +0.261 | [+0.160, +0.398] | True |
| `xgboost_minus_brf` | -0.003 | [-0.053, +0.074] | False |
| `xgboost_minus_usflux_tuned` | +0.057 | [-0.007, +0.155] | False |
| `brf_minus_usflux_tuned` | +0.060 | [+0.028, +0.104] | True |
| `usflux_tuned_minus_persistence` | +0.200 | [+0.109, +0.335] | True |
| `xgb_plus_prior_minus_xgboost` | -0.015 | [-0.021, -0.010] | True |
| `xgb_no_lat_minus_xgboost` | +0.009 | [-0.054, +0.049] | False |

### Paired Ranking Metrics (`xgboost` minus `brf`)
- **ROC AUC:** `xgboost` `0.967` [0.949, 0.980] | `brf` `0.965` [0.946, 0.978] | diff `+0.002` [-0.001, +0.005] (excludes 0: `False`)
- **Average Precision:** `xgboost` `0.409` [0.182, 0.612] | `brf` `0.363` [0.166, 0.573] | diff `+0.046` [-0.004, +0.085] (excludes 0: `False`)

### Region-Level Descriptive AUC at Each HARP's First Usable Row (`609` HARPs, `29` flaring, skipped=`0`)
- `xgboost`: `0.902` [95% CI: `0.829`, `0.959`]
- `brf`: `0.915` [95% CI: `0.858`, `0.964`]
- `USFLUX`: `0.913` [95% CI: `0.853`, `0.962`]

### Restricted First-Flare Within-HARP AUC (`19` Eligible HARPs with `>=20` `prior_mx_flares==0` pos & `>=20` `>24h` pre-1st-pos neg)
| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs > 0.7 |
|---|---|---:|---:|
| `xgboost` | 0.758 [0.611, 0.886] | 0.911 | 13/19 (0.684) |
| `brf` | 0.797 [0.651, 0.924] | 0.954 | 14/19 (0.737) |
| `USFLUX` | 0.773 [0.628, 0.902] | 1.000 | 12/19 (0.632) |

- **Paired within-HARP AUC differences:** `xgboost_minus_USFLUX`: `-0.015` [-0.140, +0.121] (excludes 0: `False`, wins `6/19`) | `brf_minus_USFLUX`: `+0.024` [-0.097, +0.162] (excludes 0: `False`, wins `6/19`)

## Population B: `has_ar == True` Test Rows Only
- **Sample:** `188,640` rows, `7,280` pos, `181,360` neg (prev `3.859%`), `189` HARPs (`29` flaring / `160` non-flaring); bootstrap: `2000` draws, `0` skipped.

### Model Metrics (Point Estimate [95% HARP-Bootstrap Percentile CI])
| Model | Thr | TSS [95% CI] | Recall [95% CI] | FPR [95% CI] | Precision [95% CI] |
|---|---:|---|---|---|---|
| `persistence` | N/A | 0.494 [0.319, 0.621] | 0.622 [0.447, 0.735] | 0.128 [0.083, 0.179] | 0.164 [0.086, 0.257] |
| `usflux_median` | N/A | 0.318 [0.268, 0.370] | 0.989 [0.977, 0.997] | 0.671 [0.619, 0.721] | 0.056 [0.034, 0.081] |
| `usflux_tuned` | 1.556e+22 | 0.654 [0.549, 0.734] | 0.874 [0.767, 0.942] | 0.219 [0.167, 0.276] | 0.138 [0.084, 0.198] |
| `logreg_usflux_rvalue` | 0.50 | 0.678 [0.570, 0.756] | 0.866 [0.758, 0.937] | 0.188 [0.140, 0.241] | 0.156 [0.097, 0.222] |
| `xgboost` | 0.25 | 0.665 [0.601, 0.724] | 0.991 [0.967, 1.000] | 0.326 [0.268, 0.388] | 0.109 [0.071, 0.152] |
| `brf` | 0.49 | 0.724 [0.635, 0.791] | 0.920 [0.827, 0.973] | 0.196 [0.147, 0.248] | 0.159 [0.101, 0.223] |
| `xgb_plus_prior` | 0.21 | 0.637 [0.573, 0.698] | 0.990 [0.966, 1.000] | 0.353 [0.296, 0.416] | 0.101 [0.065, 0.142] |
| `xgb_no_lat` | 0.42 | 0.716 [0.631, 0.785] | 0.944 [0.866, 0.989] | 0.228 [0.177, 0.284] | 0.143 [0.091, 0.200] |

### Paired TSS Differences (Point Difference [95% HARP-Bootstrap Percentile CI])
| Comparison | Point Diff | 95% CI | Excludes 0 |
|---|---:|---|---:|
| `xgboost_minus_persistence` | +0.170 | [+0.046, +0.353] | True |
| `brf_minus_persistence` | +0.229 | [+0.125, +0.372] | True |
| `xgboost_minus_brf` | -0.059 | [-0.109, +0.020] | False |
| `xgboost_minus_usflux_tuned` | +0.010 | [-0.052, +0.111] | False |
| `brf_minus_usflux_tuned` | +0.070 | [+0.036, +0.114] | True |
| `usflux_tuned_minus_persistence` | +0.160 | [+0.058, +0.294] | True |
| `xgb_plus_prior_minus_xgboost` | -0.027 | [-0.039, -0.018] | True |
| `xgb_no_lat_minus_xgboost` | +0.051 | [-0.018, +0.092] | False |

### Paired Ranking Metrics (`xgboost` minus `brf`)
- **ROC AUC:** `xgboost` `0.939` [0.908, 0.962] | `brf` `0.936` [0.902, 0.958] | diff `+0.004` [-0.001, +0.010] (excludes 0: `False`)
- **Average Precision:** `xgboost` `0.410` [0.192, 0.625] | `brf` `0.363` [0.172, 0.579] | diff `+0.046` [-0.004, +0.084] (excludes 0: `False`)

### Region-Level Descriptive AUC at Each HARP's First Usable Row (`189` HARPs, `29` flaring, skipped=`0`)
- `xgboost`: `0.783` [95% CI: `0.682`, `0.871`]
- `brf`: `0.790` [95% CI: `0.681`, `0.887`]
- `USFLUX`: `0.798` [95% CI: `0.690`, `0.891`]

### Restricted First-Flare Within-HARP AUC (`19` Eligible HARPs with `>=20` `prior_mx_flares==0` pos & `>=20` `>24h` pre-1st-pos neg)
| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs > 0.7 |
|---|---|---:|---:|
| `xgboost` | 0.758 [0.611, 0.886] | 0.911 | 13/19 (0.684) |
| `brf` | 0.797 [0.651, 0.924] | 0.954 | 14/19 (0.737) |
| `USFLUX` | 0.773 [0.628, 0.902] | 1.000 | 12/19 (0.632) |

- **Paired within-HARP AUC differences:** `xgboost_minus_USFLUX`: `-0.015` [-0.140, +0.121] (excludes 0: `False`, wins `6/19`) | `brf_minus_USFLUX`: `+0.024` [-0.097, +0.162] (excludes 0: `False`, wins `6/19`)

## Figures (Fixed Per-Model Color Mapping)
- Palette: `{'persistence': '#7f7f7f', 'usflux_median': '#bcbd22', 'usflux_tuned': '#17becf', 'logreg_usflux_rvalue': '#2ca02c', 'xgboost': '#1f77b4', 'brf': '#ff7f0e', 'xgb_plus_prior': '#d62728', 'xgb_no_lat': '#9467bd'}`
- Files: `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage6\figures\harp_timelines.png`, `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage6\figures\roc_curves.png`, `c:\Users\uav18\Desktop\viki\ML Course\rebuild\stage6\figures\pr_curves.png`.
