# Solar Flare Prediction Using Ensemble Models

This repository was rebuilt after an audit of the original pipeline. The audit found and corrected errors in flare-catalog coverage, label construction, data downloads and threshold selection. The original notebooks are kept in `legacy/` for history, and their numbers should not be used. The rebuilt pipeline, its verification and its limitations are documented below.

See `rebuild/ERRATA.md` for errata across stage reports and `verification/VERIFY_README.md` for independent Protocol B verification hashes and commands.

## Summary of Protocol B findings

- **(a)** Both models exceed a flare-history persistence baseline in a chronological test: TSS `0.811` (XGBoost) and `0.814` (BRF) against `0.553`, paired differences `+0.258` `[0.145, 0.430]` and `+0.261` `[0.160, 0.398]`, and `+0.170` and `+0.229` on NOAA-numbered regions only.
- **(b)** A tuned single USFLUX threshold reaches `0.754` `[0.651, 0.824]`, BRF is `+0.060` `[0.028, 0.104]` above it and XGBoost `+0.057` `[-0.007, 0.155]`.
- **(c)** XGBoost and BRF cannot be ranked (TSS difference `-0.003` `[-0.053, 0.074]`; AP `+0.046` `[-0.004, 0.085]`).
- **(d)** Precision is `0.107` and `0.159` at `2.1%` prevalence.
- **(e)** Adding prior flare counts gives no benefit.

## Folder Layout

- `rebuild/`: Mirrors the rebuilt project layout (`scripts/`, `reference/`, `logs/`, `STAGE_R_REPORT.md`, `ERRATA.md`, and `stage3/`, `stage4/`, `stage5/`, `stage6/` containing scripts, JSON outputs, reports, logs, Optuna studies in `stage3/studies/`, Protocol B `.npz` predictions and task JSONs in `stage3/tasks/`, and final plots in `stage6/figures/`).
- `legacy/`: Holds the archived notebooks (`01`–`04`, `Consolidated Results from the Project.ipynb`), `operational_tradeoff_curve.png`, `README.md`, and `superseded_scripts/`.
- `verification/`: Holds `protocol_b_train_rows.parquet`, `protocol_b_test_rows.parquet`, `results.json`, and `VERIFY_README.md`.
- `requirements.txt`: Python package versions tested (`Python 3.12.0`).

## Script Run Order to Regenerate `rebuild/stage3/results.json`

Scripts are committed as run. Edit `BASE` at the top of `stage3_lib.py` and of the numbered scripts; `stage4b`, `stage4c`, `stage5` and `stage6` also contain an absolute `sys.path` line. Large parquet files, `.joblib` bundles, and raw JSOC/SWPC directories (`raw_flare_data_parquet/`, `raw_sharp_data_parquet_new/`, `raw_flare_2015/`, `raw_sharp_fill/`, `labeled_dataset.parquet`, `labeled_dataset_full.parquet`, `features_dataset_full.parquet`, `clean_leakfree_comparison_bundle.joblib`, `final_arsenal_300_features_OPTIMIZED_updated.parquet`, `intermediate_deltas_ratios.parquet`) are omitted per `.gitignore` and required locally to rerun from scratch. Set `JSOC_EMAIL` before running `18_stage2e_download_remaining.py`.

1. `python rebuild/scripts/01_download_2015_flares.py` -> writes `rebuild/raw_flare_2015/*.parquet` (SWPC GOES flares, 2015-01-01 through 2016-01-02).
2. `python rebuild/scripts/02_combine_validate_flares.py` -> combines 2014 (`raw_flare_data_parquet/2014-*.parquet`) and 2015-2016 flares into `combined_flares_2014_2016.parquet` (committed in `rebuild/reference/`).
3. `python rebuild/scripts/03_download_harp_map.py` -> downloads `all_harps_with_noaa_ars_<UTC_DATE>.txt` into `rebuild/reference/` (downstream scripts expect `all_harps_with_noaa_ars_2026-12-15.txt`).
4. `python rebuild/scripts/04_05_relabel_and_verify.py` -> writes `rebuild/labeled_dataset.parquet` from `raw_sharp_data_parquet_new`.
5. `python rebuild/scripts/18_stage2e_download_remaining.py` -> downloads and validates all 730 UTC days (2014-01-01 to 2015-12-31) of `hmi.sharp_720s` into `rebuild/raw_sharp_fill/*.parquet` and writes `rebuild/logs/stage2e_manifest.csv`.
6. `python rebuild/scripts/20_stageR_load_map_label.py` -> writes `rebuild/labeled_dataset_full.parquet` and `rebuild/reference/excluded_windows_full.csv`.
7. `python rebuild/scripts/21_stageR_clean_features_verify.py` -> applies two-pass outlier cleaning, computes 55 features + `excluded_label_window` + `prior_mx_flares`, verifies deltas, and writes `rebuild/features_dataset_full.parquet`.
8. `python rebuild/stage3/scripts/stage3b_run.py --full` -> runs concurrent XGBoost and BRF Optuna tuning, 112 checkpointed Protocol B and Protocol A tasks, bootstrap, diagnostics, and Protocol B noise checks, writing `rebuild/stage3/results.json` and `rebuild/stage3/STAGE3_REPORT.md`.
9. `python rebuild/stage4/scripts/stage4_analyze.py` -> writes `rebuild/stage4/stage4_results.json` and `rebuild/stage4/figures/{harp_timelines,roc_curves,pr_curves}.png` (superseded by Stage 6 figures).
10. `python rebuild/stage4/scripts/stage4_report.py --results rebuild/stage4/stage4_results.json --out rebuild/stage4/STAGE4_REPORT.md --log-name stage4_analyze.log` -> writes `rebuild/stage4/STAGE4_REPORT.md`.
11. `python rebuild/stage4/scripts/stage4b_analyze.py` -> writes `rebuild/stage4/stage4b_results.json`.
12. `python rebuild/stage4/scripts/stage4b_report.py --results rebuild/stage4/stage4b_results.json --out rebuild/stage4/STAGE4B_REPORT.md --log-name stage4b_analyze.log` -> writes `rebuild/stage4/STAGE4B_REPORT.md`.
13. `python rebuild/stage4/scripts/stage4c_analyze.py` -> writes `rebuild/stage4/stage4c_results.json`.
14. `python rebuild/stage4/scripts/stage4c_report.py --results rebuild/stage4/stage4c_results.json --out rebuild/stage4/STAGE4C_REPORT.md --log-name stage4c_analyze.log` -> writes `rebuild/stage4/STAGE4C_REPORT.md`.
15. `python rebuild/stage5/scripts/stage5_analyze.py` -> writes `rebuild/stage5/stage5_results.json`.
16. `python rebuild/stage5/scripts/stage5_report.py --results rebuild/stage5/stage5_results.json --out rebuild/stage5/STAGE5_REPORT.md --log-name stage5_analyze.log` -> writes `rebuild/stage5/STAGE5_REPORT.md`.
17. `python rebuild/stage6/scripts/stage6_analyze.py` -> writes `rebuild/stage6/stage6_results.json` and `rebuild/stage6/figures/{harp_timelines,roc_curves,pr_curves}.png`.
18. `python rebuild/stage6/scripts/stage6_report.py --results rebuild/stage6/stage6_results.json --out rebuild/stage6/STAGE6_REPORT.md --log-name stage6_analyze.log` -> writes `rebuild/stage6/STAGE6_REPORT.md`.

## Data Acknowledgments

We acknowledge the NASA Solar Dynamics Observatory (SDO) mission, the HMI science team, the Joint Science Operations Center (JSOC) at Stanford University (`hmi.sharp_720s` and `all_harps_with_noaa_ars.txt`), and the NOAA Space Weather Prediction Center (SWPC) for public solar magnetic and flare catalog data.

## Audit findings

The earlier `README.md` and the notebooks archived in `legacy/` (preserving commit `a9c5d62` under tag `legacy-notebooks-2026-10`) used an earlier pipeline with these issues:

- **Flare catalog coverage:** The flare catalog covered only 2013 to 2014, so all 2015 records were labeled no flare.
- **Label construction:** Labels were overwritten in overlapping 24-hour windows.
- **SHARP downloads:** Earlier SHARP downloads were incomplete.
- **Threshold selection:** Decision thresholds were tuned on the test set.

## What These Results Cannot Support

- **No causal claims:** Magnetic parameter associations and persistence priors reflect active-region evolution and solar cycle state, not causal flare triggers.
- **No cross-solar-cycle generalization:** Evaluation spans 2014–2015 (Solar Cycle 24 peak/decline only); performance during solar minimum or Cycle 25 is untested.
- **No operational NRT claim:** Labels rely on definitive JSOC `hmi.sharp_720s` and retrospective SWPC catalogs (excluding the Aug–Oct 2014 JSOC AR-mapping blackout) rather than real-time NRT telemetry.
- **No ranking where paired CIs include zero:** Any model pair whose Protocol B bootstrap 95% CI for paired TSS difference includes `0` cannot be ranked as superior.
- **Protocol A independence / tuning caveat:** Repeated CV folds are correlated and overlap Protocol B tuning rows.
- No claim of detecting precursors before a region's first flare: in the restricted first-flare test neither model beats USFLUX alone.
- No claim of lead-time skill or operational readiness.
- No comparison with published TSS values, because labels, filters and splits differ.
- All intervals resample test regions only and ignore training, seed and threshold variance.
- About 45% of test rows (420 of 609 test HARPs) belong to HARPs without a NOAA AR number and are negative by construction, which is why results are also reported for numbered regions only.
