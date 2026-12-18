import os
import sys
import glob
import ctypes
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage3_lib import (
    BASE,
    FLARE_PATH,
    load_usable_dataset,
    get_protocol_b_split,
    get_protocol_a_splits,
    build_union_harp_map,
)

LAB_FULL = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
RAW_FLARE_DIR = os.path.join(BASE, "raw_flare_data_parquet")


def get_ram_gb() -> float:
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
    return stat.ullTotalPhys / (1024 ** 3)


def main():
    print(f"=== SYSTEM SPECS (for Step 1 planning) ===")
    ram_gb = get_ram_gb()
    cpus = os.cpu_count()
    workers = min(4, int(ram_gb // 3))
    threads = cpus // workers if workers > 0 else cpus
    print(f"os.cpu_count() = {cpus}, total_RAM_GB = {ram_gb:.2f}, workers = {workers}, threads_per_worker = {threads}")

    print("\n=== LOADING USABLE DATASET & UNION MAP ===")
    usable, feats, _ = load_usable_dataset()
    # Union map using full labeled dataset sources (same sources used in Stage R)
    lab_sources = pd.read_parquet(LAB_FULL, columns=["HARPNUM", "NOAA_AR", "NOAA_ARS"])
    union_map = build_union_harp_map(lab_sources)
    usable_harps = set(usable["HARPNUM"].unique().tolist())

    umap_u = union_map[union_map["HARPNUM"].isin(usable_harps)].drop_duplicates().copy()
    ar_to_harps = umap_u.groupby("AR")["HARPNUM"].apply(set).to_dict()
    harp_to_ars = umap_u.groupby("HARPNUM")["AR"].apply(set).to_dict()

    # Step 0b: NOAA ARs mapping to >1 usable HARP
    multi_harp_ars = {int(ar): sorted(hs) for ar, hs in ar_to_harps.items() if len(hs) > 1}
    print(f"\n=== STEP 0b: HARP-AR SHARING & LEAKAGE CHECK ===")
    print(f"Unique usable HARPs: {len(usable_harps)}, usable HARPs with >=1 AR: {len(harp_to_ars)}")
    print(f"Unique ARs mapped to usable HARPs: {len(ar_to_harps)}")
    print(f"NOAA ARs mapping to >1 usable HARP: {len(multi_harp_ars)}")
    for ar, hs in sorted(multi_harp_ars.items())[:25]:
        print(f"  AR {ar} -> HARPs {hs}")

    # Check Protocol B AR overlap
    trB, teB, drB = get_protocol_b_split(usable)
    harps_trB = set(usable.iloc[trB]["HARPNUM"].unique().tolist())
    harps_teB = set(usable.iloc[teB]["HARPNUM"].unique().tolist())
    ars_trB = {ar for h in harps_trB for ar in harp_to_ars.get(h, set())}
    ars_teB = {ar for h in harps_teB for ar in harp_to_ars.get(h, set())}
    both_B = sorted(ars_trB & ars_teB)
    print(f"Protocol B ARs in Train={len(ars_trB)}, Test={len(ars_teB)}, Overlap={len(both_B)} -> {both_B}")

    # Check Protocol A (HARPNUM-grouped) AR overlap
    splits_A = get_protocol_a_splits(usable, repeats=(0, 1, 2))
    all_overlap_A = []
    for r, f_idx, trA, teA in splits_A:
        h_tr = set(usable.iloc[trA]["HARPNUM"].unique().tolist())
        h_te = set(usable.iloc[teA]["HARPNUM"].unique().tolist())
        a_tr = {ar for h in h_tr for ar in harp_to_ars.get(h, set())}
        a_te = {ar for h in h_te for ar in harp_to_ars.get(h, set())}
        ov = sorted(a_tr & a_te)
        all_overlap_A.append((r, f_idx, len(ov), ov))
    folds_with_ov = [x for x in all_overlap_A if x[2] > 0]
    distinct_ov_ars_A = sorted({ar for _, _, _, ov in all_overlap_A for ar in ov})
    print(f"Protocol A (HARPNUM-grouped): folds with AR overlap = {len(folds_with_ov)} / {len(splits_A)}, distinct overlapping ARs = {len(distinct_ov_ars_A)} -> {distinct_ov_ars_A}")
    for r, f_idx, cnt, ov in folds_with_ov:
        print(f"  r={r} f={f_idx}: {cnt} ARs {ov}")

    # Connected components of HARP-AR graph on usable HARPs
    adj = defaultdict(set)
    for ar, hs in ar_to_harps.items():
        hs_list = list(hs)
        if len(hs_list) > 1:
            for i in range(len(hs_list)):
                for j in range(i + 1, len(hs_list)):
                    adj[hs_list[i]].add(hs_list[j])
                    adj[hs_list[j]].add(hs_list[i])

    harp_to_comp = {}
    comp_id = 0
    comp_sizes = []
    for h in sorted(usable_harps):
        if h in harp_to_comp:
            continue
        q = deque([h])
        comp = []
        harp_to_comp[h] = h  # use min HARPNUM in component as canonical group ID
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in harp_to_comp:
                    harp_to_comp[v] = h
                    q.append(v)
        if len(comp) > 1:
            comp_sizes.append((h, sorted(comp)))
        comp_id += 1

    print(f"Connected components across {len(usable_harps)} usable HARPs: {comp_id} (multi-HARP components: {len(comp_sizes)})")
    for cid, members in comp_sizes:
        m_ars = sorted({ar for m in members for ar in harp_to_ars.get(m, set())})
        print(f"  comp {cid}: HARPs={members}, ARs={m_ars}")

    # Check Protocol A grouped by connected component
    comp_groups = usable["HARPNUM"].map(harp_to_comp).values
    y = usable["flare"].values
    X_dummy = np.zeros((len(usable), 1), dtype=np.int8)
    print("\nProtocol A (Connected-Component Grouped) Flaring Groups per Test Fold:")
    fl_group_counts = []
    for r in (0, 1, 2):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        for f_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X_dummy, y, comp_groups)):
            assert len(set(comp_groups[tr_idx]) & set(comp_groups[te_idx])) == 0
            # Verify 0 AR overlap
            h_tr = set(usable.iloc[tr_idx]["HARPNUM"].unique().tolist())
            h_te = set(usable.iloc[te_idx]["HARPNUM"].unique().tolist())
            a_tr = {ar for h in h_tr for ar in harp_to_ars.get(h, set())}
            a_te = {ar for h in h_te for ar in harp_to_ars.get(h, set())}
            assert len(a_tr & a_te) == 0, f"Residual AR overlap {a_tr & a_te}!"
            fl_tr = int(len(np.unique(comp_groups[tr_idx][y[tr_idx] == 1])))
            fl_te = int(len(np.unique(comp_groups[te_idx][y[te_idx] == 1])))
            fl_group_counts.append(fl_te)
            print(f"  r={r} f={f_idx}: train_rows={len(tr_idx)} test_rows={len(te_idx)} train_fl_groups={fl_tr} test_fl_groups={fl_te} test_pos={int(y[te_idx].sum())}")
    print(f"Flaring groups per test fold summary: min={min(fl_group_counts)}, median={np.median(fl_group_counts):.1f}, max={max(fl_group_counts)}")

    # Step 0c: Check 2013 flares in raw_flare_data_parquet
    print("\n=== STEP 0c: 2013 FLARE CATALOG & prior_mx_flares CHECK ===")
    files_2013 = sorted(glob.glob(os.path.join(RAW_FLARE_DIR, "2013-*.parquet")))
    print(f"2013 files in raw_flare_data_parquet: {len(files_2013)} ({os.path.basename(files_2013[0])} .. {os.path.basename(files_2013[-1])})")
    dfs_13 = [pd.read_parquet(f) for f in files_2013 if os.path.getsize(f) > 0]
    f13 = pd.concat(dfs_13, ignore_index=True)
    f13["event_starttime"] = pd.to_datetime(f13["event_starttime"]).dt.tz_localize(None)
    f13["ar_noaanum"] = pd.to_numeric(f13["ar_noaanum"], errors="coerce").fillna(0).astype("int64")
    f13["cls"] = f13["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    f13 = f13.drop_duplicates(subset=["event_starttime", "fl_goescls", "ar_noaanum"]).reset_index(drop=True)

    f13_h2 = f13[
        (f13["event_starttime"] >= pd.Timestamp("2013-07-01 00:00:00"))
        & (f13["event_starttime"] <= pd.Timestamp("2013-12-31 23:59:59"))
        & (f13["cls"].isin(["M", "X"]))
    ].copy()
    print(f"2013-07-01..2013-12-31 unique M/X flares: {len(f13_h2)} (with ar>0: {(f13_h2['ar_noaanum'] > 0).sum()})")

    ars_13_h2 = set(f13_h2.loc[f13_h2["ar_noaanum"] > 0, "ar_noaanum"].unique().tolist())
    # Map to usable HARPs
    harps_with_13_mx = {h for h, ars in harp_to_ars.items() if len(ars & ars_13_h2) > 0}
    print(f"ARs in 2013-07..12 M/X: {sorted(ars_13_h2)}")
    print(f"Usable HARPs whose AR set overlaps 2013-07..12 M/X flares: {sorted(harps_with_13_mx)}")

    # Usable rows in 2014-01 to 2014-03
    m_q1 = (usable["T_REC"] >= pd.Timestamp("2014-01-01 00:00:00")) & (usable["T_REC"] < pd.Timestamp("2014-04-01 00:00:00"))
    u_q1 = usable[m_q1]
    affected = u_q1[(u_q1["prior_mx_flares"] == 0) & (u_q1["HARPNUM"].isin(harps_with_13_mx))]
    pct = 100.0 * len(affected) / len(u_q1)
    print(f"Usable rows in 2014-01..2014-03: {len(u_q1)}")
    print(f"Rows in 2014-01..2014-03 with prior_mx_flares==0 & AR had M/X in 2013-07-01..2013-12-31: {len(affected)} ({pct:.4f}%)")
    if len(affected) > 0:
        print("Affected HARPs:", affected.groupby("HARPNUM").size().to_dict())


if __name__ == "__main__":
    main()
