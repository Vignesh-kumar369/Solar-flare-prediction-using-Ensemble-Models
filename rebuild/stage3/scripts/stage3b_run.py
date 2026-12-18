import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import subprocess
import sys
import time
import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage3b_lib import (
    BASE,
    THRESHOLD_GRID_EXT,
    MIN_THR_EXT,
    MAX_THR_EXT,
    load_usable_dataset,
    attach_harp_ar_groups,
    get_protocol_b_split,
    get_protocol_a_splits_cc,
    get_system_parallel_config,
    compute_metrics,
    select_oof_threshold,
    fit_eval_logistic_baseline_ext,
    bootstrap_protocol_b,
    compute_protocol_b_diagnostics,
    confusion_counts,
)
from stage3b_report import generate_report

STAGE3_DIR = os.path.join(BASE, "rebuild", "stage3")
TASKS_DIR = os.path.join(STAGE3_DIR, "tasks")
STUDY_DIR = os.path.join(STAGE3_DIR, "studies")

_WORKER_STATE = {}


def _init_worker(feats_55: list[str], xgb_params: dict, brf_params: dict, n_threads: int, tasks_dir: str | None):
    usable, _, _ = load_usable_dataset()
    usable, grp_info = attach_harp_ar_groups(usable)
    _WORKER_STATE["df"] = usable
    _WORKER_STATE["grp_info"] = grp_info
    _WORKER_STATE["feats_55"] = feats_55
    _WORKER_STATE["xgb_params"] = xgb_params
    _WORKER_STATE["brf_params"] = brf_params
    _WORKER_STATE["n_threads"] = int(n_threads)
    _WORKER_STATE["tasks_dir"] = tasks_dir


def tune_xgboost(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_trials: int, study_path: str) -> tuple[dict, float]:
    # Fixed nthread=4 and n_jobs=4 everywhere for XGBoost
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
                nthread=4,
                n_jobs=4,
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


def tune_brf(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_trials: int, study_path: str, n_jobs: int = 8) -> tuple[dict, float]:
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
            clf = BalancedRandomForestClassifier(**params, random_state=0, n_jobs=n_jobs)
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            p = clf.predict_proba(X_tr[va_i])[:, 1]
            aps.append(float(average_precision_score(y_tr[va_i], p)) if y_tr[va_i].sum() > 0 else 0.0)
        return float(np.mean(aps))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    joblib.dump(study, study_path)
    return dict(study.best_params), float(study.best_value)


def run_single_model_task(
    df: pd.DataFrame,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    protocol: str,
    repeat: int,
    fold: int,
    m_name: str,
    feats_55: list[str],
    xgb_params: dict,
    brf_params: dict,
    brf_threads: int = 4,
    xgb_threads: int = 4,
    random_state: int = 0,
    tasks_dir: str | None = None,
    task_id_override: str | None = None,
) -> tuple[dict, np.ndarray]:
    task_id = task_id_override or f"{protocol}_r{repeat}_f{fold}_{m_name}"
    if tasks_dir is not None:
        meta_path = os.path.join(tasks_dir, f"{task_id}.json")
        pred_path = os.path.join(tasks_dir, f"{task_id}.npz")
        if os.path.exists(meta_path) and (protocol != "B" or task_id_override is not None or os.path.exists(pred_path)):
            with open(meta_path, "r", encoding="utf-8") as f:
                m_dict = json.load(f)
            y_pred = np.load(pred_path)["y_pred"] if os.path.exists(pred_path) else None
            return m_dict, y_pred

    t0 = time.time()
    y_tr = df["flare"].values[tr_idx]
    y_te = df["flare"].values[te_idx]
    g_tr_cc = df["harp_ar_group"].values[tr_idx]
    g_te_harp = df["HARPNUM"].values[te_idx]
    n_fl_groups_te = int(df.iloc[te_idx].loc[df.iloc[te_idx]["flare"] == 1, "harp_ar_group"].nunique())
    n_groups_te = int(df.iloc[te_idx]["harp_ar_group"].nunique())

    feats_plus_prior = feats_55 + ["prior_mx_flares"]
    feats_no_lat = [f for f in feats_55 if f != "LAT_FWT"]

    thr = None
    oof_tss = None
    if m_name == "persistence":
        y_pred = (df["prior_mx_flares"].values[te_idx] > 0).astype(np.int8)
        y_score = y_pred.astype(np.float64)
    elif m_name == "usflux_median":
        med_tr = float(np.median(df["USFLUX"].values[tr_idx]))
        y_pred = (df["USFLUX"].values[te_idx] > med_tr).astype(np.int8)
        y_score = y_pred.astype(np.float64)
    elif m_name == "logreg_usflux_rvalue":
        X_tr_2 = df[["USFLUX", "R_VALUE"]].values[tr_idx]
        X_te_2 = df[["USFLUX", "R_VALUE"]].values[te_idx]
        thr, oof_tss, y_score, y_pred = fit_eval_logistic_baseline_ext(X_tr_2, y_tr, g_tr_cc, X_te_2, grid=THRESHOLD_GRID_EXT)
    elif m_name in ("xgboost", "xgb_plus_prior", "xgb_no_lat"):
        m_cols = feats_55 if m_name == "xgboost" else (feats_plus_prior if m_name == "xgb_plus_prior" else feats_no_lat)
        X_tr = df[m_cols].values[tr_idx]
        X_te = df[m_cols].values[te_idx]

        def _fp_xgb(x_a, y_a, x_b):
            np_a = int(y_a.sum())
            nn_a = len(y_a) - np_a
            spw = (nn_a / np_a) if np_a > 0 else 1.0
            c = XGBClassifier(
                **xgb_params,
                tree_method="hist",
                scale_pos_weight=spw,
                random_state=random_state,
                nthread=xgb_threads,
                n_jobs=xgb_threads,
                eval_metric="logloss",
            )
            c.fit(x_a, y_a)
            return c.predict_proba(x_b)[:, 1]

        thr, oof_tss = select_oof_threshold(X_tr, y_tr, g_tr_cc, _fp_xgb, grid=THRESHOLD_GRID_EXT)
        y_score = _fp_xgb(X_tr, y_tr, X_te)
        y_pred = (y_score >= thr).astype(np.int8)
    elif m_name == "brf":
        X_tr = df[feats_55].values[tr_idx]
        X_te = df[feats_55].values[te_idx]

        def _fp_brf(x_a, y_a, x_b):
            c = BalancedRandomForestClassifier(**brf_params, random_state=random_state, n_jobs=brf_threads)
            c.fit(x_a, y_a)
            return c.predict_proba(x_b)[:, 1]

        thr, oof_tss = select_oof_threshold(X_tr, y_tr, g_tr_cc, _fp_brf, grid=THRESHOLD_GRID_EXT)
        y_score = _fp_brf(X_tr, y_tr, X_te)
        y_pred = (y_score >= thr).astype(np.int8)
    else:
        raise ValueError(f"Unknown model name: {m_name}")

    elapsed = time.time() - t0
    m_dict = compute_metrics(y_te, y_score, y_pred, g_te_harp)
    is_min_edge = bool(thr is not None and abs(thr - MIN_THR_EXT) < 1e-9)
    is_max_edge = bool(thr is not None and abs(thr - MAX_THR_EXT) < 1e-9)
    m_dict["task_id"] = task_id
    m_dict["protocol"] = protocol
    m_dict["repeat"] = int(repeat)
    m_dict["fold"] = int(fold)
    m_dict["model"] = m_name
    m_dict["n_groups"] = n_groups_te
    m_dict["n_flaring_groups"] = n_fl_groups_te
    m_dict["threshold"] = thr
    m_dict["is_min_threshold"] = is_min_edge
    m_dict["is_max_threshold"] = is_max_edge
    m_dict["oof_tss"] = oof_tss
    m_dict["confusion_matrix"] = confusion_counts(y_te, y_pred)
    m_dict["xgb_threads"] = int(xgb_threads)
    m_dict["brf_threads"] = int(brf_threads)
    m_dict["random_state"] = int(random_state)
    m_dict["fit_eval_sec"] = float(round(elapsed, 3))

    if tasks_dir is not None:
        pred_path = os.path.join(tasks_dir, f"{task_id}.npz")
        meta_path = os.path.join(tasks_dir, f"{task_id}.json")
        if protocol == "B" and task_id_override is None:
            tmp_npz = pred_path + ".tmp.npz"
            np.savez_compressed(tmp_npz, y_pred=y_pred, y_score=y_score)
            os.replace(tmp_npz, pred_path)
        tmp_json = meta_path + ".tmp"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(m_dict, f, indent=2)
        os.replace(tmp_json, meta_path)

    return m_dict, y_pred


def _worker_exec(job: tuple) -> dict:
    protocol, repeat, fold, m_name, tr_idx, te_idx = job
    m_dict, _ = run_single_model_task(
        df=_WORKER_STATE["df"],
        tr_idx=tr_idx,
        te_idx=te_idx,
        protocol=protocol,
        repeat=repeat,
        fold=fold,
        m_name=m_name,
        feats_55=_WORKER_STATE["feats_55"],
        xgb_params=_WORKER_STATE["xgb_params"],
        brf_params=_WORKER_STATE["brf_params"],
        brf_threads=_WORKER_STATE["n_threads"],
        xgb_threads=4,
        random_state=0,
        tasks_dir=_WORKER_STATE["tasks_dir"],
    )
    return m_dict


def cmd_tune_only(model_kind: str):
    os.makedirs(STUDY_DIR, exist_ok=True)
    usable, feats_55, _ = load_usable_dataset()
    usable, _ = attach_harp_ar_groups(usable)
    trB, _, _ = get_protocol_b_split(usable)
    X_trB = usable[feats_55].values[trB]
    y_trB = usable["flare"].values[trB]
    g_trB_cc = usable["harp_ar_group"].values[trB]

    t0 = time.time()
    if model_kind == "xgb":
        params, ap = tune_xgboost(X_trB, y_trB, g_trB_cc, 20, os.path.join(STUDY_DIR, "stage3_xgb_study.pkl"))
        dt = time.time() - t0
        print(f"TUNED XGBOOST (nthread=4, n_jobs=4, 20 trials, {dt:.2f}s): AP={ap:.4f}, params={params}", flush=True)
    elif model_kind == "brf":
        params, ap = tune_brf(X_trB, y_trB, g_trB_cc, 20, os.path.join(STUDY_DIR, "stage3_brf_study.pkl"), n_jobs=8)
        dt = time.time() - t0
        print(f"TUNED BRF (n_jobs=8, 20 trials, {dt:.2f}s): AP={ap:.4f}, params={params}", flush=True)
    else:
        raise ValueError(model_kind)


def cmd_verify_step3():
    sys_cfg = get_system_parallel_config()
    print(f"System specs: os.cpu_count()={sys_cfg['cpu_count']}, total_RAM_GB={sys_cfg['total_ram_gb']}, "
          f"workers={sys_cfg['workers']}, threads_per_worker={sys_cfg['threads_per_worker']}", flush=True)
    print(f"Extended threshold grid: len={len(THRESHOLD_GRID_EXT)}, min={MIN_THR_EXT}, max={MAX_THR_EXT}", flush=True)

    usable, feats_55, _ = load_usable_dataset()
    usable, grp_info = attach_harp_ar_groups(usable)
    splits_A = get_protocol_a_splits_cc(usable, grp_info["harp_to_ars"], repeats=(0,))
    _, _, tr0, te0 = splits_A[0]

    xgb_test = {
        "n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10,
        "reg_lambda": 1.0, "gamma": 0.5,
    }
    brf_test = {
        "n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10, "max_features": "sqrt",
    }

    print("\n=== STEP 3 EQUIVALENCE & REPRODUCIBILITY CHECK (Protocol A r=0, f=0) ===", flush=True)
    seq_res = {}
    for m_name in ("xgboost", "brf"):
        m_seq, _ = run_single_model_task(
            usable, tr0, te0, "A", 0, 0, m_name, feats_55, xgb_test, brf_test,
            brf_threads=8, xgb_threads=4, random_state=0, tasks_dir=None,
        )
        seq_res[m_name] = m_seq
        print(f"[Sequential] {m_name}: TSS={m_seq['tss']:.6f}, thr={m_seq['threshold']}, CM={m_seq['confusion_matrix']}, "
              f"AUC={m_seq['roc_auc']:.6f}, AP={m_seq['average_precision']:.6f}, time={m_seq['fit_eval_sec']}s", flush=True)

    jobs = [("A", 0, 0, m_name, tr0, te0) for m_name in ("xgboost", "brf")]

    def _run_workers(run_lbl: str) -> dict:
        out = {}
        with ProcessPoolExecutor(
            max_workers=sys_cfg["workers"],
            initializer=_init_worker,
            initargs=(feats_55, xgb_test, brf_test, sys_cfg["threads_per_worker"], None),
        ) as ex:
            for res in ex.map(_worker_exec, jobs):
                out[res["model"]] = res
                print(f"[{run_lbl}] {res['model']}: TSS={res['tss']:.6f}, thr={res['threshold']}, CM={res['confusion_matrix']}, "
                      f"AUC={res['roc_auc']:.6f}, AP={res['average_precision']:.6f}, time={res['fit_eval_sec']}s", flush=True)
        return out

    wrk1 = _run_workers("Worker Run #1")
    wrk2 = _run_workers("Worker Run #2")

    check_keys = ("tss", "threshold", "confusion_matrix", "roc_auc", "average_precision")
    all_ok = True
    for m_name in ("xgboost", "brf"):
        s, w1, w2 = seq_res[m_name], wrk1[m_name], wrk2[m_name]
        eq_sw = all(s[k] == w1[k] for k in check_keys)
        eq_w12 = all(w1[k] == w2[k] for k in check_keys)
        print(f"CHECK {m_name}: seq==wrk1 -> {eq_sw}, wrk1==wrk2 -> {eq_w12}", flush=True)
        if not (eq_sw and eq_w12):
            print(f"  MISMATCH {m_name}: seq={ {k: s[k] for k in check_keys} } | wrk1={ {k: w1[k] for k in check_keys} } | wrk2={ {k: w2[k] for k in check_keys} }", flush=True)
            all_ok = False
    if not all_ok:
        raise SystemExit("STEP 3 VERIFICATION FAILED — STOPPING.")
    print("STEP 3 EQUIVALENCE & REPRODUCIBILITY PASSED.", flush=True)


def cmd_full():
    os.makedirs(TASKS_DIR, exist_ok=True)
    os.makedirs(STUDY_DIR, exist_ok=True)
    t_wall_start = time.time()
    sys_cfg = get_system_parallel_config()

    print("=== STAGE 3b STEP 4 FULL EVALUATION ===", flush=True)
    print(f"System: cpu_count={sys_cfg['cpu_count']}, RAM_GB={sys_cfg['total_ram_gb']}, "
          f"workers={sys_cfg['workers']}, threads_per_worker={sys_cfg['threads_per_worker']}", flush=True)

    # Launch concurrent Optuna tuning subprocesses (XGBoost 4 threads, BRF 8 threads)
    t_tune0 = time.time()
    script_self = os.path.abspath(__file__)
    xgb_log_path = os.path.join(STAGE3_DIR, "logs", "stage3b_tune_xgb.log")
    brf_log_path = os.path.join(STAGE3_DIR, "logs", "stage3b_tune_brf.log")
    with open(xgb_log_path, "w", encoding="utf-8") as fx, open(brf_log_path, "w", encoding="utf-8") as fb:
        p_xgb = subprocess.Popen([sys.executable, script_self, "--tune-only", "xgb"], stdout=fx, stderr=subprocess.STDOUT)
        p_brf = subprocess.Popen([sys.executable, script_self, "--tune-only", "brf"], stdout=fb, stderr=subprocess.STDOUT)
        rc_xgb = p_xgb.wait()
        rc_brf = p_brf.wait()
    t_tune_wall = time.time() - t_tune0
    if rc_xgb != 0 or rc_brf != 0:
        raise RuntimeError(f"Tuning subprocess failed: rc_xgb={rc_xgb}, rc_brf={rc_brf}")

    xgb_study = joblib.load(os.path.join(STUDY_DIR, "stage3_xgb_study.pkl"))
    brf_study = joblib.load(os.path.join(STUDY_DIR, "stage3_brf_study.pkl"))
    xgb_params, xgb_ap = dict(xgb_study.best_params), float(xgb_study.best_value)
    brf_params, brf_ap = dict(brf_study.best_params), float(brf_study.best_value)
    print(f"Concurrent tuning done in {t_tune_wall:.2f}s | XGB AP={xgb_ap:.4f} {xgb_params} | BRF AP={brf_ap:.4f} {brf_params}", flush=True)

    usable, feats_55, _ = load_usable_dataset()
    usable, grp_info = attach_harp_ar_groups(usable)
    trB, teB, drB = get_protocol_b_split(usable)
    splits_A = get_protocol_a_splits_cc(usable, grp_info["harp_to_ars"], repeats=(0, 1, 2))
    models = ["persistence", "usflux_median", "logreg_usflux_rvalue", "xgboost", "brf", "xgb_plus_prior", "xgb_no_lat"]

    jobs = [("B", 0, 0, m_name, trB, teB) for m_name in models]
    for r, f_idx, trA, teA in splits_A:
        for m_name in models:
            jobs.append(("A", r, f_idx, m_name, trA, teA))

    pending_jobs = []
    results_map = {}
    for job in jobs:
        p, r, f_idx, m_name, _, _ = job
        tid = f"{p}_r{r}_f{f_idx}_{m_name}"
        meta_path = os.path.join(TASKS_DIR, f"{tid}.json")
        pred_path = os.path.join(TASKS_DIR, f"{tid}.npz")
        if os.path.exists(meta_path) and (p != "B" or os.path.exists(pred_path)):
            with open(meta_path, "r", encoding="utf-8") as f:
                results_map[tid] = json.load(f)
        else:
            pending_jobs.append(job)

    print(f"Tasks total={len(jobs)}, cached={len(results_map)}, pending={len(pending_jobs)}", flush=True)
    t_eval0 = time.time()
    if pending_jobs:
        with ProcessPoolExecutor(
            max_workers=sys_cfg["workers"],
            initializer=_init_worker,
            initargs=(feats_55, xgb_params, brf_params, sys_cfg["threads_per_worker"], TASKS_DIR),
        ) as ex:
            fut_to_tid = {ex.submit(_worker_exec, j): f"{j[0]}_r{j[1]}_f{j[2]}_{j[3]}" for j in pending_jobs}
            done_cnt = len(results_map)
            for fut in as_completed(fut_to_tid):
                tid = fut_to_tid[fut]
                res = fut.result()
                results_map[tid] = res
                done_cnt += 1
                print(f"  [{done_cnt}/{len(jobs)}] {tid}: TSS={res['tss']:.3f}, thr={res['threshold']}, time={res['fit_eval_sec']}s", flush=True)
    t_eval_tasks = time.time() - t_eval0

    # Protocol B bootstrap & diagnostics
    metrics_B = {m: results_map[f"B_r0_f0_{m}"] for m in models}
    preds_B = {m: np.load(os.path.join(TASKS_DIR, f"B_r0_f0_{m}.npz"))["y_pred"] for m in models}

    t0 = time.time()
    boot_B = bootstrap_protocol_b(usable["flare"].values[teB], usable["HARPNUM"].values[teB], preds_B, n_boot=2000, seed=0)
    t_boot_B = time.time() - t0
    print(f"Bootstrap B (2000 resamples, skipped={boot_B['n_skipped']}, {t_boot_B:.2f}s)", flush=True)

    t0 = time.time()
    diag_B = compute_protocol_b_diagnostics(usable.iloc[teB].copy(), preds_B, usable)
    t_diag_B = time.time() - t0
    print(f"Diagnostics B completed in {t_diag_B:.2f}s", flush=True)

    # Protocol A aggregation + fold table metadata
    folds_A = []
    for r, f_idx, trA, teA in splits_A:
        m_fold = {m: results_map[f"A_r{r}_f{f_idx}_{m}"] for m in models}
        folds_A.append({"repeat": int(r), "fold": int(f_idx), "metrics": m_fold})

    agg_A = {}
    stat_keys = ["tss", "recall", "fpr", "precision", "roc_auc", "average_precision", "brier"]
    for m_name in models:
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
        diffs = [f["metrics"][m_name]["tss"] - f["metrics"]["persistence"]["tss"] for f in folds_A]
        d_arr = np.asarray(diffs, dtype=np.float64)
        agg_A[m_name]["tss_diff_vs_persistence"] = {
            "mean": float(d_arr.mean()),
            "sd": float(d_arr.std(ddof=1)) if len(d_arr) > 1 else 0.0,
            "min": float(d_arr.min()),
            "max": float(d_arr.max()),
        }

    # Edge threshold counts per model
    edge_counts = {}
    for m_name in models:
        b_item = metrics_B[m_name]
        a_items = [f["metrics"][m_name] for f in folds_A]
        all_items = [b_item] + a_items
        edge_counts[m_name] = {
            "total_tasks": len(all_items),
            "thresholded": b_item["threshold"] is not None,
            "n_min_edge": int(sum(1 for x in all_items if x["is_min_threshold"])),
            "n_max_edge": int(sum(1 for x in all_items if x["is_max_threshold"])),
            "b_edge": "min" if b_item["is_min_threshold"] else ("max" if b_item["is_max_threshold"] else "none"),
            "a_min_edge": int(sum(1 for x in a_items if x["is_min_threshold"])),
            "a_max_edge": int(sum(1 for x in a_items if x["is_max_threshold"])),
        }

    # Step 5: Noise check on Protocol B
    t_noise0 = time.time()
    noise_specs = [
        ("noise_xgb_seed1", "xgboost", 1, 4, 4, "xgboost"),
        ("noise_xgb_seed2", "xgboost", 2, 4, 4, "xgboost"),
        ("noise_brf_seed1", "brf", 1, 4, 4, "brf"),
        ("noise_brf_seed2", "brf", 2, 4, 4, "brf"),
        ("noise_xgb_nthread8", "xgboost", 0, 8, 8, "xgboost"),
    ]
    noise_results = []
    for n_id, m_name, rs, x_th, b_th, ref_m in noise_specs:
        md, _ = run_single_model_task(
            df=usable,
            tr_idx=trB,
            te_idx=teB,
            protocol="B",
            repeat=0,
            fold=0,
            m_name=m_name,
            feats_55=feats_55,
            xgb_params=xgb_params,
            brf_params=brf_params,
            brf_threads=b_th,
            xgb_threads=x_th,
            random_state=rs,
            tasks_dir=TASKS_DIR,
            task_id_override=n_id,
        )
        main_md = metrics_B[ref_m]
        row_n = {
            "label": n_id,
            "model": m_name,
            "random_state": rs,
            "threads": x_th if m_name == "xgboost" else b_th,
            "threshold": md["threshold"],
            "thr_diff_vs_main": float(round(md["threshold"] - main_md["threshold"], 4)),
            "tss": md["tss"],
            "tss_diff_vs_main": float(md["tss"] - main_md["tss"]),
            "recall": md["recall"],
            "fpr": md["fpr"],
            "roc_auc": md["roc_auc"],
            "average_precision": md["average_precision"],
            "confusion_matrix": md["confusion_matrix"],
        }
        noise_results.append(row_n)
        print(f"  [NoiseCheck] {n_id}: TSS={row_n['tss']:.4f} (diff={row_n['tss_diff_vs_main']:+.4f}), thr={row_n['threshold']} (diff={row_n['thr_diff_vs_main']:+.4f})", flush=True)
    t_noise = time.time() - t_noise0

    total_wall = time.time() - t_wall_start
    results = {
        "config": {
            "dry_run": False,
            "n_optuna_trials": 20,
            "optuna_seed": 0,
            "inner_cv_folds": 3,
            "inner_cv_seed": 0,
            "grouping": "connected_components_harp_ar_graph",
            "n_components": grp_info["n_components"],
            "n_multi_harp_components": grp_info["n_multi_harp_components"],
            "xgb_threads": 4,
            "brf_tune_threads": 8,
            "brf_worker_threads": sys_cfg["threads_per_worker"],
            "threshold_grid": [float(round(float(x), 4)) for x in THRESHOLD_GRID_EXT],
            "threshold_grid_min": MIN_THR_EXT,
            "threshold_grid_max": MAX_THR_EXT,
            "protocol_a_repeats": [0, 1, 2],
            "protocol_a_n_splits": 5,
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 0,
            "n_features": len(feats_55),
            "system": sys_cfg,
            "dataset_summary": {
                "rows": int(len(usable)),
                "positives": int(usable["flare"].sum()),
                "harps": int(usable["HARPNUM"].nunique()),
                "n_components": grp_info["n_components"],
                "flaring_harps": int(usable.loc[usable["flare"] == 1, "HARPNUM"].nunique()),
                "flaring_groups": int(usable.loc[usable["flare"] == 1, "harp_ar_group"].nunique()),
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
                "train_pos": int(usable["flare"].values[trB].sum()),
                "train_harps": int(usable.iloc[trB]["HARPNUM"].nunique()),
                "train_flaring_harps": int(usable.iloc[trB].loc[usable.iloc[trB]["flare"] == 1, "HARPNUM"].nunique()),
                "test_rows": int(len(teB)),
                "test_pos": int(usable["flare"].values[teB].sum()),
                "test_harps": int(usable.iloc[teB]["HARPNUM"].nunique()),
                "test_flaring_harps": int(usable.iloc[teB].loc[usable.iloc[teB]["flare"] == 1, "HARPNUM"].nunique()),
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
        "edge_thresholds": edge_counts,
        "noise_check_protocol_b": noise_results,
        "timings_sec": {
            "tune_concurrent_wall": round(t_tune_wall, 2),
            "eval_parallel_tasks": round(t_eval_tasks, 2),
            "bootstrap_b": round(t_boot_B, 2),
            "diagnostics_b": round(t_diag_B, 2),
            "noise_check": round(t_noise, 2),
            "total_wall": round(total_wall, 2),
        },
    }

    res_path = os.path.join(STAGE3_DIR, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {res_path} | total_wall={total_wall:.2f}s ({total_wall/60:.2f} min)", flush=True)

    rep_path = os.path.join(STAGE3_DIR, "STAGE3_REPORT.md")
    generate_report(res_path, rep_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tune-only", choices=["xgb", "brf"])
    p.add_argument("--verify-step3", action="store_true")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.tune_only:
        cmd_tune_only(args.tune_only)
    elif args.verify_step3:
        cmd_verify_step3()
    elif args.full:
        cmd_full()
    else:
        p.error("Specify --tune-only, --verify-step3, or --full")


if __name__ == "__main__":
    main()
