STAGE3_REPORT.md: "mean" values in the bootstrap block are bootstrap means. Point differences are in stage6/STAGE6_REPORT.md (xgboost minus persistence +0.258, brf minus persistence +0.261).
STAGE4_REPORT.md: "HARP-equal TSS" ignores false alarms inside flaring HARPs and is not a TSS. "HARP max ROC AUC" uses whole-lifetime maxima and is not a forecast metric (persistence scores 0.980). Do not use either.
STAGE4B/4C: the "first-flare setting" includes all positive rows of each HARP. The restricted version (prior_mx_flares == 0) is in STAGE6_REPORT.md.
Stage 3 lead-time tables: persistence recall in the prior == 0 subset is 0 by construction.
Stage 4 figures are superseded by stage6/figures (colour mismatch).
Full-population TSS includes 420 test HARPs with no NOAA AR number, which cannot be positive by construction. See Stage 5 and Stage 6 for the numbered-regions-only results.
Hyperparameter search hit its boundary (XGBoost max_depth 2, learning rate near 0.01; BRF max_depth 4). Cleaning Pass B uses rows after T (86 rows, 1 positive). The 2013 flare history is absent from prior_mx_flares (81 rows affected).
STAGE3_REPORT.md: ROC AUC and AP entries for persistence and usflux_median are hard-label values and are not meaningful. Brier values are not comparable across models.
