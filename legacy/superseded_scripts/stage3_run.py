import argparse
import json
import os
import time
import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from stage3_lib import (
    THRESHOLD_GRID,
    bootstrap_protocol_b,
    compute_metrics,
    compute_protocol_b_diagnostics,
    fit_eval_logistic_baseline,
    get_protocol_a_splits,
    get_protocol_b_split,
    load_usable_dataset,
    select_oof_threshold,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")


def sample_5pct_harps(usable: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fl_harps = np.sort(usable.loc[usable["flare"] == 1, "HARPNUM"].unique())
    non_harps = np.sort(usable.loc[usable["flare"] == 0, "HARPNUM"].unique())
    non_only = np.setdiff1d(non_harps, fl_harps)

    n_fl = max(2, int(round(0.05 * len(fl_harps))))
    n_non = max(2, int(round(0.05 * len(non_only))))
    chosen_fl = rng.choice(fl_harps, size=n_fl, replace=False)
    chosen_non = rng.choice(non_only, size=n_non, replace=False)
    chosen = set(chosen_fl.tolist()) | set(chosen_non.tolist())
    sub = usable[usable["HARPNUM"].isin(chosen)].copy().reset_index(drop=True)
    return sub


def tune_xgboost(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_trials: int, study_path: str) -> tuple[dict, float]:
    if os.path.exists(study_path):
        study = joblib.load(study_path)
        if len(study.trials) >= n_trials:
            return dict(study.best_params), float(study.best_value)

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    folds = list(sgkf.split(X_tr, y_tr, g_tr))

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 50),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
        }
        aps = []
        for tr_i, va_i in folds:
            if len(np.unique(y_tr[tr_i])) < 2:
                aps.append(0.0)
                continue
            n_pos = int(y_tr[tr_i].sum())
            n_neg = len(tr_i) - n_pos
            spw = (n_neg / n_pos) if n_pos > 0 else 1.0
            clf = XGBClassifier(
                **params,
                tree_method="hist",
                scale_pos_weight=spw,
                random_state=0,
                n_jobs=-1,
                eval_metric="logloss",
            )
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            p = clf.predict_proba(X_tr[va_i])[:, 1]
            aps.append(float(average_precision_score(y_tr[va_i], p)) if y_tr[va_i].sum() > 0 else 0.0)
        return float(np.mean(aps))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    joblib.dump(study, study_path)
    return dict(study.best_params), float(study.best_value)


def tune_brf(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_trials: int, study_path: str) -> tuple[dict, float]:
    if os.path.exists(study_path):
        study = joblib.load(study_path)
        if len(study.trials) >= n_trials:
            return dict(study.best_params), float(study.best_value)

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    folds = list(sgkf.split(X_tr, y_tr, g_tr))

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 50),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3]),
        }
        aps = []
        for tr_i, va_i in folds:
            if len(np.unique(y_tr[tr_i])) < 2:
                aps.append(0.0)
                continue
            clf = BalancedRandomForestClassifier(**params, random_state=0, n_jobs=-1)
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            p = clf.predict_proba(X_tr[va_i])[:, 1]
            aps.append(float(average_precision_score(y_tr[va_i], p)) if y_tr[va_i].sum() > 0 else 0.0)
        return float(np.mean(aps))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    joblib.dump(study, study_path)
    return dict(study.best_params), float(study.best_value)


def eval_split_with_checkpoints(
    split_tag: str,
    protocol: str,
    repeat: int,
    fold: int,
    df_sub: pd.DataFrame,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    feats_55: list[str],
    xgb_params: dict,
    brf_params: dict,
    ckpt_dir: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    y_tr = df_sub["flare"].values[tr_idx]
    y_te = df_sub["flare"].values[te_idx]
    g_tr = df_sub["HARPNUM"].values[tr_idx]
    g_te = df_sub["HARPNUM"].values[te_idx]

    feats_plus_prior = feats_55 + ["prior_mx_flares"]
    feats_no_lat = [f for f in feats_55 if f != "LAT_FWT"]
    assert len(feats_plus_prior) == 56 and len(feats_no_lat) == 54

    model_specs = [
        ("persistence", None),
        ("usflux_median", None),
        ("logreg_usflux_rvalue", None),
        ("xgboost", feats_55),
        ("brf", feats_55),
        ("xgb_plus_prior", feats_plus_prior),
        ("xgb_no_lat", feats_no_lat),
    ]

    split_metrics = {}
    split_preds = {}

    for m_name, m_cols in model_specs:
        meta_path = os.path.join(ckpt_dir, f"{protocol}_r{repeat}_f{fold}_{m_name}.json")
        pred_path = os.path.join(ckpt_dir, f"{protocol}_r{repeat}_f{fold}_{m_name}.npz")
        if os.path.exists(meta_path) and os.path.exists(pred_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                split_metrics[m_name] = json.load(f)
            split_preds[m_name] = np.load(pred_path)["y_pred"]
            continue

        t0 = time.time()
        thr = None
        oof_tss = None

        if m_name == "persistence":
            y_pred = (df_sub["prior_mx_flares"].values[te_idx] > 0).astype(np.int8)
            y_score = y_pred.astype(np.float64)
        elif m_name == "usflux_median":
            med_tr = float(np.median(df_sub["USFLUX"].values[tr_idx]))
            y_pred = (df_sub["USFLUX"].values[te_idx] > med_tr).astype(np.int8)
            y_score = y_pred.astype(np.float64)
        elif m_name == "logreg_usflux_rvalue":
            X_tr_2 = df_sub[["USFLUX", "R_VALUE"]].values[tr_idx]
            X_te_2 = df_sub[["USFLUX", "R_VALUE"]].values[te_idx]
            thr, oof_tss, y_score, y_pred = fit_eval_logistic_baseline(X_tr_2, y_tr, g_tr, X_te_2)
        elif m_name in ("xgboost", "xgb_plus_prior", "xgb_no_lat"):
            X_tr = df_sub[m_cols].values[tr_idx]
            X_te = df_sub[m_cols].values[te_idx]

            def _fp_xgb(x_a, y_a, x_b):
                np_a = int(y_a.sum())
                nn_a = len(y_a) - np_a
                spw = (nn_a / np_a) if np_a > 0 else 1.0
                c = XGBClassifier(**xgb_params, tree_method="hist", scale_pos_weight=spw, random_state=0, n_jobs=-1, eval_metric="logloss")
                c.fit(x_a, y_a)
                return c.predict_proba(x_b)[:, 1]

            thr, oof_tss = select_oof_threshold(X_tr, y_tr, g_tr, _fp_xgb)
            y_score = _fp_xgb(X_tr, y_tr, X_te)
            y_pred = (y_score >= thr).astype(np.int8)
        elif m_name == "brf":
            X_tr = df_sub[m_cols].values[tr_idx]
            X_te = df_sub[m_cols].values[te_idx]

            def _fp_brf(x_a, y_a, x_b):
                c = BalancedRandomForestClassifier(**brf_params, random_state=0, n_jobs=-1)
                c.fit(x_a, y_a)
                return c.predict_proba(x_b)[:, 1]

            thr, oof_tss = select_oof_threshold(X_tr, y_tr, g_tr, _fp_brf)
            y_score = _fp_brf(X_tr, y_tr, X_te)
            y_pred = (y_score >= thr).astype(np.int8)

        elapsed = time.time() - t0
        m_dict = compute_metrics(y_te, y_score, y_pred, g_te)
        m_dict["threshold"] = thr
        m_dict["oof_tss"] = oof_tss
        m_dict["fit_eval_sec"] = float(round(elapsed, 3))

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(m_dict, f, indent=2)
        np.savez_compressed(pred_path, y_pred=y_pred, y_score=y_score)
        split_metrics[m_name] = m_dict
        split_preds[m_name] = y_pred

    print(f"  [{split_tag}] " + ", ".join(f"{k}: TSS={split_metrics[k]['tss']:.3f}" for k in split_metrics), flush=True)
    return split_metrics, split_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run 5% HARP stratified dry run (2 Optuna trials, 1 repeat of Protocol A)")
    args = parser.parse_args()

    out_root = os.path.join(STAGE3_DIR, "dry_run") if args.dry_run else STAGE3_DIR
    ckpt_dir = os.path.join(out_root, "checkpoints")
    study_dir = os.path.join(out_root, "studies")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(study_dir, exist_ok=True)

    n_trials = 2 if args.dry_run else 20
    repeats_A = (0,) if args.dry_run else (0, 1, 2)
    n_boot = 2000

    t_start = time.time()
    usable_full, feats_55, _ = load_usable_dataset()
    df_run = sample_5pct_harps(usable_full, seed=0) if args.dry_run else usable_full

    print(f"=== STAGE 3 RUN ({'DRY RUN 5%' if args.dry_run else 'FULL'}) ===", flush=True)
    print(f"Rows={len(df_run)}, Pos={int(df_run['flare'].sum())}, HARPs={df_run['HARPNUM'].nunique()}, "
          f"Flaring HARPs={df_run.loc[df_run['flare']==1, 'HARPNUM'].nunique()}", flush=True)

    # Protocol B split
    trB, teB, drB = get_protocol_b_split(df_run)
    print(f"Protocol B: Train={len(trB)} (pos={int(df_run.iloc[trB]['flare'].sum())}, fl_harps={df_run.iloc[trB].loc[df_run.iloc[trB]['flare']==1,'HARPNUM'].nunique()}), "
          f"Test={len(teB)} (pos={int(df_run.iloc[teB]['flare'].sum())}, fl_harps={df_run.iloc[teB].loc[df_run.iloc[teB]['flare']==1,'HARPNUM'].nunique()})", flush=True)

    # Tune once on Protocol B training rows
    X_trB = df_run[feats_55].values[trB]
    y_trB = df_run["flare"].values[trB]
    g_trB = df_run["HARPNUM"].values[trB]

    t0 = time.time()
    xgb_params, xgb_ap = tune_xgboost(X_trB, y_trB, g_trB, n_trials, os.path.join(study_dir, "stage3_xgb_study.pkl"))
    t_tune_xgb = time.time() - t0
    print(f"Tuned XGBoost ({n_trials} trials, {t_tune_xgb:.2f}s): AP={xgb_ap:.4f}, params={xgb_params}", flush=True)

    t0 = time.time()
    brf_params, brf_ap = tune_brf(X_trB, y_trB, g_trB, n_trials, os.path.join(study_dir, "stage3_brf_study.pkl"))
    t_tune_brf = time.time() - t0
    print(f"Tuned BRF ({n_trials} trials, {t_tune_brf:.2f}s): AP={brf_ap:.4f}, params={brf_params}", flush=True)

    # Evaluate Protocol B
    t0 = time.time()
    metrics_B, preds_B = eval_split_with_checkpoints(
        "Protocol_B", "B", 0, 0, df_run, trB, teB, feats_55, xgb_params, brf_params, ckpt_dir
    )
    t_eval_B = time.time() - t0

    t0 = time.time()
    boot_B = bootstrap_protocol_b(df_run["flare"].values[teB], df_run["HARPNUM"].values[teB], preds_B, n_boot=n_boot, seed=0)
    t_boot_B = time.time() - t0
    print(f"Bootstrap B ({n_boot} resamples, skipped={boot_B['n_skipped']}, {t_boot_B:.2f}s)", flush=True)

    t0 = time.time()
    diag_B = compute_protocol_b_diagnostics(df_run.iloc[teB].copy(), preds_B, usable_full)
    t_diag_B = time.time() - t0
    print(f"Diagnostics B completed in {t_diag_B:.2f}s", flush=True)

    # Evaluate Protocol A
    t0 = time.time()
    splits_A = get_protocol_a_splits(df_run, repeats=repeats_A)
    folds_A = []
    for r, f_idx, trA, teA in splits_A:
        m_fold, _ = eval_split_with_checkpoints(
            f"Protocol_A_r{r}_f{f_idx}", "A", r, f_idx, df_run, trA, teA, feats_55, xgb_params, brf_params, ckpt_dir
        )
        folds_A.append({"repeat": int(r), "fold": int(f_idx), "metrics": m_fold})
    t_eval_A = time.time() - t0

    # Aggregate Protocol A (mean, SD, min, max + paired diff vs persistence)
    model_names = list(metrics_B.keys())
    agg_A = {}
    stat_keys = ["tss", "recall", "fpr", "precision", "roc_auc", "average_precision", "brier"]
    for m_name in model_names:
        agg_A[m_name] = {}
        for sk in stat_keys:
            vals = [f["metrics"][m_name][sk] for f in folds_A if f["metrics"][m_name][sk] is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                agg_A[m_name][sk] = {
                    "mean": float(arr.mean()),
                    "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "n_valid_folds": len(vals),
                }
        # Paired TSS difference vs persistence
        diffs = [f["metrics"][m_name]["tss"] - f["metrics"]["persistence"]["tss"] for f in folds_A]
        d_arr = np.asarray(diffs, dtype=np.float64)
        agg_A[m_name]["tss_diff_vs_persistence"] = {
            "mean": float(d_arr.mean()),
            "sd": float(d_arr.std(ddof=1)) if len(d_arr) > 1 else 0.0,
            "min": float(d_arr.min()),
            "max": float(d_arr.max()),
        }

    total_sec = time.time() - t_start
    results = {
        "config": {
            "dry_run": bool(args.dry_run),
            "n_optuna_trials": n_trials,
            "optuna_seed": 0,
            "inner_cv_folds": 3,
            "inner_cv_seed": 0,
            "threshold_grid": [float(round(x, 4)) for x in THRESHOLD_GRID],
            "protocol_a_repeats": list(repeats_A),
            "protocol_a_n_splits": 5,
            "bootstrap_resamples": n_boot,
            "bootstrap_seed": 0,
            "n_features": len(feats_55),
            "features_55": feats_55,
            "dataset_summary": {
                "rows": int(len(df_run)),
                "positives": int(df_run["flare"].sum()),
                "harps": int(df_run["HARPNUM"].nunique()),
                "flaring_harps": int(df_run.loc[df_run["flare"] == 1, "HARPNUM"].nunique()),
            },
        },
        "tuning": {
            "xgb_best_params": xgb_params,
            "xgb_best_inner_ap": xgb_ap,
            "brf_best_params": brf_params,
            "brf_best_inner_ap": brf_ap,
        },
        "protocol_b": {
            "split": {
                "train_rows": int(len(trB)),
                "train_pos": int(df_run.iloc[trB]["flare"].sum()),
                "train_harps": int(df_run.iloc[trB]["HARPNUM"].nunique()),
                "train_flaring_harps": int(df_run.iloc[trB].loc[df_run.iloc[trB]["flare"] == 1, "HARPNUM"].nunique()),
                "test_rows": int(len(teB)),
                "test_pos": int(df_run.iloc[teB]["flare"].sum()),
                "test_harps": int(df_run.iloc[teB]["HARPNUM"].nunique()),
                "test_flaring_harps": int(df_run.iloc[teB].loc[df_run.iloc[teB]["flare"] == 1, "HARPNUM"].nunique()),
                "dropped_rows": int(len(drB)),
            },
            "metrics": metrics_B,
            "bootstrap": boot_B,
            "diagnostics": diag_B,
        },
        "protocol_a": {
            "folds": folds_A,
            "aggregate": agg_A,
        },
        "timings_sec": {
            "tune_xgb": round(t_tune_xgb, 2),
            "tune_brf": round(t_tune_brf, 2),
            "eval_protocol_b": round(t_eval_B, 2),
            "bootstrap_b": round(t_boot_B, 2),
            "diagnostics_b": round(t_diag_B, 2),
            "eval_protocol_a": round(t_eval_A, 2),
            "total": round(total_sec, 2),
        },
    }

    res_path = os.path.join(out_root, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {res_path} | Timings (s): {results['timings_sec']}", flush=True)


if __name__ == "__main__":
    main()
