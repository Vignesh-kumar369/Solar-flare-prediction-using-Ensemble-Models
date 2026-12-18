import ctypes
import os
import sys
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage3_lib import (
    BASE,
    LAB_FULL_PATH,
    FEAT_FULL_PATH,
    FLARE_PATH,
    HARP_MAP_PATH,
    load_usable_dataset,
    get_protocol_b_split,
    compute_tss,
    compute_metrics,
    select_oof_threshold,
    bootstrap_protocol_b,
    build_union_harp_map,
    compute_protocol_b_diagnostics,
)

THRESHOLD_GRID_EXT = np.unique(
    np.concatenate([np.arange(0.005, 0.05, 0.005), np.arange(0.05, 0.96, 0.01)])
)
MIN_THR_EXT = float(round(float(THRESHOLD_GRID_EXT[0]), 4))
MAX_THR_EXT = float(round(float(THRESHOLD_GRID_EXT[-1]), 4))


def fit_eval_logistic_baseline_ext(
    X_tr_2: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te_2: np.ndarray,
    grid=THRESHOLD_GRID_EXT,
):
    def _fp(x_tr, y_in, x_val):
        sc = StandardScaler()
        x_tr_s = sc.fit_transform(x_tr)
        x_val_s = sc.transform(x_val)
        clf = LogisticRegression(class_weight="balanced", random_state=0, max_iter=1000)
        clf.fit(x_tr_s, y_in)
        return clf.predict_proba(x_val_s)[:, 1]

    thr, oof_tss = select_oof_threshold(X_tr_2, y_tr, g_tr, _fp, grid=grid)
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(X_tr_2)
    x_te_s = sc.transform(X_te_2)
    clf = LogisticRegression(class_weight="balanced", random_state=0, max_iter=1000)
    clf.fit(x_tr_s, y_tr)
    te_score = clf.predict_proba(x_te_s)[:, 1]
    te_pred = (te_score >= thr).astype(np.int8)
    return thr, oof_tss, te_score, te_pred


def get_system_parallel_config() -> dict:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    total_ram_gb = float(stat.ullTotalPhys / (1024 ** 3))
    cpu_count = int(os.cpu_count() or 1)
    workers = min(4, max(1, int(total_ram_gb // 3)))
    threads_per_worker = max(1, cpu_count // workers)
    return {
        "cpu_count": cpu_count,
        "total_ram_gb": round(total_ram_gb, 2),
        "workers": workers,
        "threads_per_worker": threads_per_worker,
    }


def attach_harp_ar_groups(usable: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    lab_sources = pd.read_parquet(LAB_FULL_PATH, columns=["HARPNUM", "NOAA_AR", "NOAA_ARS"])
    union_map = build_union_harp_map(lab_sources)
    usable_harps = sorted(usable["HARPNUM"].unique().tolist())
    usable_harp_set = set(usable_harps)

    umap_u = union_map[union_map["HARPNUM"].isin(usable_harp_set)].drop_duplicates().copy()
    ar_to_harps = umap_u.groupby("AR")["HARPNUM"].apply(set).to_dict()
    harp_to_ars = umap_u.groupby("HARPNUM")["AR"].apply(set).to_dict()

    adj = defaultdict(set)
    for _, hs in ar_to_harps.items():
        hs_list = list(hs)
        if len(hs_list) > 1:
            for i in range(len(hs_list)):
                for j in range(i + 1, len(hs_list)):
                    adj[hs_list[i]].add(hs_list[j])
                    adj[hs_list[j]].add(hs_list[i])

    harp_to_comp = {}
    multi_comps = 0
    for h in usable_harps:
        if h in harp_to_comp:
            continue
        q = deque([h])
        comp = []
        harp_to_comp[h] = h
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in harp_to_comp:
                    harp_to_comp[v] = h
                    q.append(v)
        if len(comp) > 1:
            multi_comps += 1

    out = usable.copy()
    out["harp_ar_group"] = out["HARPNUM"].map(harp_to_comp).astype("int64")
    info = {
        "n_usable_harps": len(usable_harps),
        "n_components": len(set(harp_to_comp.values())),
        "n_multi_harp_components": multi_comps,
        "harp_to_ars": harp_to_ars,
    }
    return out, info


def get_protocol_a_splits_cc(usable: pd.DataFrame, harp_to_ars: dict, repeats=(0, 1, 2)):
    X_dummy = np.zeros((len(usable), 1), dtype=np.int8)
    y = usable["flare"].values
    groups = usable["harp_ar_group"].values
    splits = []
    for r in repeats:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        for f_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X_dummy, y, groups)):
            assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
            h_tr = set(usable.iloc[tr_idx]["HARPNUM"].unique().tolist())
            h_te = set(usable.iloc[te_idx]["HARPNUM"].unique().tolist())
            assert len(h_tr & h_te) == 0
            a_tr = {ar for h in h_tr for ar in harp_to_ars.get(h, set())}
            a_te = {ar for h in h_te for ar in harp_to_ars.get(h, set())}
            assert len(a_tr & a_te) == 0, f"AR overlap found in r={r} f={f_idx}: {a_tr & a_te}"
            splits.append((r, f_idx, tr_idx, te_idx))
    return splits


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
