import os
import joblib
import numpy as np
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
OLD_LAB = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
NEW_LAB = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
EXCLUDED_CSV = os.path.join(BASE, "rebuild", "reference", "excluded_windows_full.csv")
FLARES_PATH = os.path.join(BASE, "rebuild", "combined_flares_2014_2016.parquet")
HARP_MAP_PATH = os.path.join(BASE, "rebuild", "reference", "all_harps_with_noaa_ars_2026-12-15.txt")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")
OLD_FEATURES_PATH = os.path.join(BASE, "final_arsenal_300_features_OPTIMIZED_updated.parquet")
IDR_PATH = os.path.join(BASE, "intermediate_deltas_ratios.parquet")

OUT_FEATURES_FULL = os.path.join(BASE, "rebuild", "features_dataset_full.parquet")
DELTA_EXTREMES_LOG = os.path.join(BASE, "rebuild", "logs", "21b_delta_extremes.log")

FEATURES_55 = list(joblib.load(BUNDLE_PATH)["features"])
BASE_17 = [f for f in FEATURES_55 if not f.endswith(("_d6h", "_d12h")) and "_per_FLUX" not in f]
RATIO_FEATURES = ["HELICITY_per_FLUX", "VERT_CURRENT_per_FLUX"]
DELTA_SOURCES = [f for f in BASE_17 if f != "LAT_FWT"] + RATIO_FEATURES
DELTA_COLS = [f"{c}_d6h" for c in DELTA_SOURCES] + [f"{c}_d12h" for c in DELTA_SOURCES]


def build_union_harp_map(df_all: pd.DataFrame) -> pd.DataFrame:
    hm = pd.read_csv(HARP_MAP_PATH, sep=r"\s+", header=0, dtype=str)
    hm["HARPNUM"] = pd.to_numeric(hm["HARPNUM"], errors="raise").astype("int64")
    hm_exp = hm.assign(AR=hm["NOAA_ARS"].fillna("").str.split(",")).explode("AR")
    hm_exp["AR"] = pd.to_numeric(hm_exp["AR"], errors="coerce")
    hm_exp = hm_exp.dropna(subset=["AR"])
    hm_exp["AR"] = hm_exp["AR"].astype("int64")
    hm_exp = hm_exp[hm_exp["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates()

    na_df = df_all.loc[df_all["NOAA_AR"] > 0, ["HARPNUM", "NOAA_AR"]].drop_duplicates().rename(columns={"NOAA_AR": "AR"})
    s_ars = df_all[["HARPNUM", "NOAA_ARS"]].drop_duplicates().copy()
    s_ars = s_ars[~s_ars["NOAA_ARS"].astype(str).str.strip().isin(["", "MISSING", "NONE", "None", "nan", "NaN", "0"])]
    s_ars = s_ars.assign(AR=s_ars["NOAA_ARS"].astype(str).str.split(",")).explode("AR")
    s_ars["AR"] = pd.to_numeric(s_ars["AR"], errors="coerce")
    s_ars = s_ars.dropna(subset=["AR"])
    s_ars["AR"] = s_ars["AR"].astype("int64")
    s_ars = s_ars[s_ars["AR"] > 0][["HARPNUM", "AR"]].drop_duplicates()

    union_df = pd.concat([hm_exp, na_df, s_ars], ignore_index=True).drop_duplicates().reset_index(drop=True)
    return union_df


def main():
    df = pd.read_parquet(NEW_LAB)
    df = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
    n_raw = len(df)
    pos_raw = int(df["flare"].sum())
    harps_raw = int(df["HARPNUM"].nunique())
    fharps_raw = int(df.loc[df["flare"] == 1, "HARPNUM"].nunique())

    # Identify old HARPs for 46-new-HARP contribution tracking
    old_lab = pd.read_parquet(OLD_LAB)
    old_harps_set = set(old_lab["HARPNUM"].unique())
    new_46_harps = set(df["HARPNUM"].unique()) - old_harps_set
    assert len(new_46_harps) == 46

    # Reconstruct Stage 2c assertion targets from old_lab
    old_infcut = np.zeros(len(old_lab), dtype=bool)
    old_mid20_feats = []
    for c in BASE_17:
        s = old_lab[c].values
        fin = s[np.isfinite(s)]
        sc = max(abs(float(np.quantile(fin, 0.001))), abs(float(np.quantile(fin, 0.999))))
        old_infcut |= np.isinf(s) | (np.isfinite(s) & (np.abs(s) > 1000.0 * sc))
        m_mid = np.isfinite(s) & (np.abs(s) > 20.0 * sc) & (np.abs(s) <= 1000.0 * sc)
        for h, t in zip(old_lab.loc[m_mid, "HARPNUM"], old_lab.loc[m_mid, "T_REC_TAI"]):
            old_mid20_feats.append((int(h), str(t), c))
    assert len(old_mid20_feats) == 5, f"Expected 5 Stage 2c mid20 feature entries, got {len(old_mid20_feats)}"
    keys_39 = set(zip(old_lab.loc[old_infcut, "HARPNUM"].astype(int), old_lab.loc[old_infcut, "T_REC_TAI"].astype(str)))
    assert len(keys_39) == 39

    # =========================================================
    # 1. TWO-PASS CLEANING
    # =========================================================
    print("=== 1. TWO-PASS BASE FEATURE CLEANING ===")
    harps = df["HARPNUM"].values
    n = len(df)
    flagged_matrix = {}  # c -> boolean mask
    flagged_any = np.zeros(n, dtype=bool)
    pre_flagged_nan = np.zeros(n, dtype=bool)
    newly_flagged_any = np.zeros(n, dtype=bool)

    for c in BASE_17:
        s = df[c].values.astype(np.float64)
        fin = np.isfinite(s)
        abs_s = np.abs(s)
        p999_orig = float(np.quantile(abs_s[fin], 0.999))

        # Pass A: non-finite OR |v| > 20 * p99.9(|v|)
        pass_a = (~fin) | (abs_s > 20.0 * p999_orig)

        # Pass B: among not flagged in Pass A, compute +-5 neighbor median using only finite & not-Pass-A neighbors
        # Skip Pass B when < 3 valid neighbors exist
        valid_val = np.where(~pass_a, abs_s, np.nan)
        nbrs = np.full((n, 10), np.nan, dtype=np.float64)
        ci = 0
        for k in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
            if k < 0:
                sn = -k
                nbrs[sn:, ci] = np.where(harps[sn:] == harps[:-sn], valid_val[:-sn], np.nan)
            else:
                nbrs[:-k, ci] = np.where(harps[:-k] == harps[k:], valid_val[k:], np.nan)
            ci += 1

        n_valid_nbr = np.sum(np.isfinite(nbrs), axis=1)
        eligible_b = (~pass_a) & (n_valid_nbr >= 3)
        nbr_med = np.full(n, np.nan, dtype=np.float64)
        nbr_med[eligible_b] = np.nanmedian(nbrs[eligible_b], axis=1)

        pass_b = eligible_b & (abs_s > 20.0 * nbr_med) & (abs_s > p999_orig)
        flag_c = pass_a | pass_b
        flagged_matrix[c] = flag_c

        non_nan_flagged = flag_c & (~np.isnan(s))
        pre_flagged_nan |= np.isnan(s)
        newly_flagged_any |= non_nan_flagged
        flagged_any |= flag_c

        # Blank ONLY the flagged feature on that record
        df.loc[flag_c, c] = np.nan

        s_clean = df[c].values.astype(np.float64)
        fin_clean = s_clean[np.isfinite(s_clean)]
        p999_clean = float(np.quantile(np.abs(fin_clean), 0.999))
        max_abs_clean = float(np.max(np.abs(fin_clean)))
        ratio_orig = max_abs_clean / p999_orig
        ratio_clean = max_abs_clean / p999_clean
        assert ratio_orig < 20.0 and ratio_clean < 20.0, f"{c} exceeded 20x after cleaning: orig={ratio_orig}, clean={ratio_clean}"

        n_nan_pre = int(np.isnan(s).sum())
        n_inf = int(np.isinf(s).sum())
        n_pass_a_fin = int((pass_a & fin).sum())
        n_pass_b = int(pass_b.sum())
        print(f"  {c:9s} | pre_nan={n_nan_pre:6d} | inf={n_inf:2d} | passA_gt20x={n_pass_a_fin:2d} | passB_nbr={n_pass_b:2d} | "
              f"total_flagged={int(flag_c.sum()):6d} | max|v|/p99.9_orig={ratio_orig:5.2f} | max|v|/p99.9_clean={ratio_clean:5.2f}")

    print(f"\nRows with >=1 flagged base feature (incl pre-existing NaNs): {int(flagged_any.sum())} (pos={int(df.loc[flagged_any, 'flare'].sum())})")
    print(f"Rows with >=1 NEWLY flagged feature (inf/PassA/PassB, excl NaN-only): {int(newly_flagged_any.sum())} (pos={int(df.loc[newly_flagged_any, 'flare'].sum())})")

    # Assertions
    row_key_idx = {(int(h), str(t)): i for i, (h, t) in enumerate(zip(df["HARPNUM"], df["T_REC_TAI"]))}

    flagged_keys = {k for k, i in row_key_idx.items() if flagged_any[i]}
    assert len(keys_39 - flagged_keys) == 0, f"Missed Stage 2c 39-set: {keys_39 - flagged_keys}"
    for h, t, c in old_mid20_feats:
        i = row_key_idx[(h, t)]
        assert flagged_matrix[c][i], f"Missed Stage 2c 20x-1000x entry: {(h, t, c)}"

    assert flagged_any[row_key_idx[(4638, "2014.10.01_18:24:00_TAI")]], "Missed HARP 4638 2014.10.01_18:24:00"

    # Every escaping row from 20c_check_escaping_outliers.log
    esc_targets = {
        "TOTUSJH": [(4638, "2014.10.01_18:24:00_TAI"), (4638, "2014.10.01_18:48:00_TAI"), (4838, "2014.11.15_17:36:00_TAI"), (4838, "2014.11.15_17:48:00_TAI")],
        "TOTUSJZ": [(4638, "2014.10.01_18:24:00_TAI")],
        "SAVNCPP": [(4638, "2014.10.01_18:24:00_TAI")],
        "ABSNJZH": [(4638, "2014.10.01_18:24:00_TAI"), (4638, "2014.10.01_18:48:00_TAI"), (4838, "2014.11.15_17:36:00_TAI"), (4838, "2014.11.15_17:48:00_TAI")],
        "MEANJZH": [
            (3672, "2014.01.21_13:00:00_TAI"), (3672, "2014.01.21_14:12:00_TAI"), (3672, "2014.01.21_14:24:00_TAI"),
            (3672, "2014.01.21_16:48:00_TAI"), (4292, "2014.06.26_23:24:00_TAI"), (4292, "2014.06.26_23:48:00_TAI"),
            (4638, "2014.10.01_18:24:00_TAI"), (4638, "2014.10.01_18:48:00_TAI"), (4638, "2014.10.02_12:12:00_TAI"),
            (4638, "2014.10.02_17:24:00_TAI"), (4838, "2014.11.15_17:36:00_TAI"), (4838, "2014.11.15_17:48:00_TAI"),
            (4892, "2014.12.03_09:48:00_TAI"), (4892, "2014.12.03_10:12:00_TAI"),
        ],
    }
    for feat, kt_list in esc_targets.items():
        for kt in kt_list:
            assert flagged_matrix[feat][row_key_idx[kt]], f"Missed escaping outlier {(feat, kt)}"
    print("ALL CLEANING ASSERTIONS PASSED (39-set, 5-set, 4638, 20c escaping rows, 2 NaN-surrounded MEANJZH, all <20x).")

    # =========================================================
    # 2. FEATURES (55 MODEL FEATURES + AUXILIARY COLUMNS)
    # =========================================================
    print("\n=== 2. COMPUTING 55 FEATURES (merge_asof backward, tol=6m) ===")
    # Also mark which rows are within 12h after a gap (>12 min) BEFORE filtering
    df["_prev_dt_min"] = df.groupby("HARPNUM")["T_REC_TAI_dt"].diff().dt.total_seconds() / 60.0
    gap_rows = df[df["_prev_dt_min"] > 12.0][["HARPNUM", "T_REC_TAI_dt"]].copy()

    df = df.sort_values(["T_REC_TAI_dt", "HARPNUM"]).reset_index(drop=True)
    usflux_nz = df["USFLUX"].where(df["USFLUX"] != 0, np.nan)
    df["HELICITY_per_FLUX"] = df["TOTUSJH"] / usflux_nz
    df["VERT_CURRENT_per_FLUX"] = df["TOTUSJZ"] / usflux_nz

    tol = pd.Timedelta(minutes=6)
    ref_cols = ["HARPNUM", "T_REC_TAI_dt"] + DELTA_SOURCES
    right = df[ref_cols].copy()
    df["_target_6h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=6)
    df["_target_12h"] = df["T_REC_TAI_dt"] - pd.Timedelta(hours=12)

    m6 = pd.merge_asof(
        df[["HARPNUM", "_target_6h"]],
        right.rename(columns={"T_REC_TAI_dt": "_matched_6h_tai", **{c: f"{c}__p6" for c in DELTA_SOURCES}}),
        left_on="_target_6h", right_on="_matched_6h_tai", by="HARPNUM", direction="backward", tolerance=tol, allow_exact_matches=True,
    )
    m12 = pd.merge_asof(
        df[["HARPNUM", "_target_12h"]],
        right.rename(columns={"T_REC_TAI_dt": "_matched_12h_tai", **{c: f"{c}__p12" for c in DELTA_SOURCES}}),
        left_on="_target_12h", right_on="_matched_12h_tai", by="HARPNUM", direction="backward", tolerance=tol, allow_exact_matches=True,
    )
    for c in DELTA_SOURCES:
        df[f"{c}_d6h"] = df[c] - m6[f"{c}__p6"]
        df[f"{c}_d12h"] = df[c] - m12[f"{c}__p12"]
        df[f"_{c}__p6"] = m6[f"{c}__p6"]
        df[f"_{c}__p12"] = m12[f"{c}__p12"]

    df["_matched_6h_tai"] = m6["_matched_6h_tai"]
    df["_matched_12h_tai"] = m12["_matched_12h_tai"]

    # excluded_label_window
    excl_df = pd.read_csv(EXCLUDED_CSV)
    excl_mask = np.zeros(len(df), dtype=bool)
    for _, w in excl_df.iterrows():
        excl_mask |= (df["T_REC"] >= pd.Timestamp(w["start_utc"])) & (df["T_REC"] <= pd.Timestamp(w["end_utc"]))
    df["excluded_label_window"] = excl_mask

    # prior_mx_flares using union HARP-to-AR map
    union_map = build_union_harp_map(df)
    flares = pd.read_parquet(FLARES_PATH)
    flares["class_letter"] = flares["fl_goescls"].astype(str).str.strip().str[0].str.upper()
    fl_mx = flares[flares["class_letter"].isin(["M", "X"]) & (flares["ar_noaanum"] > 0)].copy()
    fl_mx_harp = fl_mx.merge(union_map, left_on="ar_noaanum", right_on="AR", how="inner")
    harp_flare_times = {
        int(h): np.sort(grp["event_starttime"].values.astype("datetime64[ns]"))
        for h, grp in fl_mx_harp.groupby("HARPNUM")
    }
    prior_counts = np.zeros(len(df), dtype=np.int32)
    t_utc_arr = df["T_REC"].values.astype("datetime64[ns]")
    for h, idx in df.groupby("HARPNUM").groups.items():
        ev_times = harp_flare_times.get(int(h))
        if ev_times is not None:
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            prior_counts[idx_arr] = np.searchsorted(ev_times, t_utc_arr[idx_arr], side="left")
    df["prior_mx_flares"] = prior_counts

    # Drop reasons
    harp_first_tai = df.groupby("HARPNUM")["T_REC_TAI_dt"].transform("min")
    any_nan_55 = df[FEATURES_55].isna().any(axis=1)
    c_src_nan_T = df[BASE_17 + RATIO_FEATURES].isna().any(axis=1)
    c_first_12h = (df["T_REC_TAI_dt"] - harp_first_tai) < pd.Timedelta(hours=12)
    c_gap_no_match = df["_matched_6h_tai"].isna() | df["_matched_12h_tai"].isna()

    r_src_T = any_nan_55 & c_src_nan_T
    r_first12 = any_nan_55 & (~r_src_T) & c_first_12h
    r_gap = any_nan_55 & (~r_src_T) & (~r_first12) & c_gap_no_match
    r_src_lookback = any_nan_55 & (~r_src_T) & (~r_first12) & (~r_gap)
    assert (r_src_T.astype(int) + r_first12.astype(int) + r_gap.astype(int) + r_src_lookback.astype(int) == any_nan_55.astype(int)).all()

    for name, mask in [("ALL ROWS", pd.Series(True, index=df.index)), ("excluded_label_window == False", ~df["excluded_label_window"])]:
        sub_all = df[mask]
        sub_drop = df[mask & any_nan_55]
        sub_keep = df[mask & (~any_nan_55)]
        print(f"\n[Drop Summary: {name}]")
        print(f"  Before -> rows={len(sub_all)}, pos={int(sub_all['flare'].sum())}, harps={sub_all['HARPNUM'].nunique()}, flaring_harps={sub_all.loc[sub_all['flare']==1,'HARPNUM'].nunique()}")
        print(f"  Dropped-> rows={len(sub_drop)}, pos_lost={int(sub_drop['flare'].sum())}")
        print(f"    1. Missing/blanked source at T:     {int((mask & r_src_T).sum())} (pos={int(df.loc[mask & r_src_T,'flare'].sum())})")
        print(f"    2. First 12h of HARP:               {int((mask & r_first12).sum())} (pos={int(df.loc[mask & r_first12,'flare'].sum())})")
        print(f"    3. Data gaps (no match within 6m):  {int((mask & r_gap).sum())} (pos={int(df.loc[mask & r_gap,'flare'].sum())})")
        print(f"    4. Missing/blanked lookback source: {int((mask & r_src_lookback).sum())} (pos={int(df.loc[mask & r_src_lookback,'flare'].sum())})")
        print(f"  After  -> rows={len(sub_keep)}, pos={int(sub_keep['flare'].sum())}, harps={sub_keep['HARPNUM'].nunique()}, flaring_harps={sub_keep.loc[sub_keep['flare']==1,'HARPNUM'].nunique()}")

    # Keep auxiliary source/audit columns temporarily for delta diagnostics & regression check
    keep_cols = [c for c in df.columns if not c.startswith("_")]
    clean_df = df.loc[~any_nan_55, keep_cols].sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
    assert np.isfinite(clean_df[FEATURES_55].values).all()
    clean_df.to_parquet(OUT_FEATURES_FULL, index=False)
    print(f"\nSaved {OUT_FEATURES_FULL}: {len(clean_df)} rows x {clean_df.shape[1]} cols ({os.path.getsize(OUT_FEATURES_FULL)} bytes)")

    # =========================================================
    # 3. DELTA EXTREMES REPORT (36 deltas, max|d|/p99.9(|d|) + top 10 with sources)
    # =========================================================
    print("\n=== 3. DELTA EXTREMES SUMMARY (full top-10 tables saved to 21b_delta_extremes.log) ===")
    clean_idx_df = df.loc[~any_nan_55].sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
    with open(DELTA_EXTREMES_LOG, "w", encoding="utf-8") as lf:
        for dc in DELTA_COLS:
            src_col = dc.rsplit("_d", 1)[0]
            sfx = "p6" if dc.endswith("_d6h") else "p12"
            t_lbl = "T-6h" if sfx == "p6" else "T-12h"
            v = clean_idx_df[dc].values
            p999_d = float(np.quantile(np.abs(v), 0.999))
            max_d = float(np.max(np.abs(v)))
            ratio_d = max_d / p999_d
            line = f"  {dc:28s} | max|d|={max_d:11.4e} | p99.9(|d|)={p999_d:11.4e} | max|d|/p99.9={ratio_d:6.2f}"
            print(line)
            lf.write(line + "\n")
            top10 = clean_idx_df.assign(_a=np.abs(v)).sort_values("_a", ascending=False).head(10)
            sub_t = top10[["HARPNUM", "T_REC_TAI", dc, src_col, f"_{src_col}__{sfx}"]].rename(
                columns={src_col: "val_T", f"_{src_col}__{sfx}": f"val_{t_lbl}"}
            )
            lf.write(sub_t.to_string(index=False) + "\n\n")

    # =========================================================
    # 4. REGRESSION TEST VS OLD FILE
    # =========================================================
    print("\n=== 4. REGRESSION TEST VS final_arsenal_300_features_OPTIMIZED_updated.parquet ===")
    old_df = pd.read_parquet(OLD_FEATURES_PATH, columns=["HARPNUM", "T_REC"] + DELTA_COLS)
    idr = pd.read_parquet(IDR_PATH, columns=["HARPNUM", "T_REC"]).sort_values(["HARPNUM", "T_REC"]).reset_index(drop=True)
    idr["old_span_6h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(30)).dt.total_seconds() / 60.0
    idr["old_span_12h_min"] = (idr["T_REC"] - idr.groupby("HARPNUM")["T_REC"].shift(60)).dt.total_seconds() / 60.0
    old_with_span = old_df.merge(idr, on=["HARPNUM", "T_REC"], how="left")

    new_aud = clean_idx_df[["HARPNUM", "T_REC_TAI_dt", "_matched_6h_tai", "_matched_12h_tai"] + DELTA_COLS].copy()
    new_aud["new_span_6h_min"] = (new_aud["T_REC_TAI_dt"] - new_aud["_matched_6h_tai"]).dt.total_seconds() / 60.0
    new_aud["new_span_12h_min"] = (new_aud["T_REC_TAI_dt"] - new_aud["_matched_12h_tai"]).dt.total_seconds() / 60.0

    joined = new_aud.merge(old_with_span, left_on=["HARPNUM", "T_REC_TAI_dt"], right_on=["HARPNUM", "T_REC"], how="inner", suffixes=("_new", "_old"))
    exact_new = joined[(joined["new_span_6h_min"] == 360.0) & (joined["new_span_12h_min"] == 720.0)]
    exact_both = exact_new[(exact_new["old_span_6h_min"] == 360.0) & (exact_new["old_span_12h_min"] == 720.0)]

    max_abs_f32 = 0.0
    max_abs_f64 = 0.0
    max_rel = 0.0
    max_col = ""
    match_mask = np.ones(len(exact_both), dtype=bool)
    for c in DELTA_COLS:
        vn = exact_both[f"{c}_new"].values
        vo = exact_both[f"{c}_old"].values
        d64 = np.abs(vn - vo)
        d32 = np.abs(vn.astype(np.float32) - vo)
        if float(d64.max()) > max_abs_f64:
            max_abs_f64 = float(d64.max())
            max_col = c
        max_abs_f32 = max(max_abs_f32, float(d32.max()))
        max_rel = max(max_rel, float(np.where(d64 == 0, 0.0, d64 / np.maximum(np.abs(vn), 1e-30)).max()))
        match_mask &= (d32 <= (1e-12 + 1e-5 * np.abs(vo)))

    print(f"Common keys: {len(joined)}, exact_new: {len(exact_new)}, exact_both: {len(exact_both)}")
    print(f"Matches on exact_both: {int(match_mask.sum())} / {len(exact_both)}, "
          f"max_abs(f32 cast)={max_abs_f32:.3e}, max_abs(f64 vs f32)={max_abs_f64:.3e} ({max_col}), max_rel={max_rel:.3e}")

    # =========================================================
    # 5. BRUTE-FORCE DELTA CHECKS: 1,000 RANDOM + 200 POST-GAP (seed 42)
    # =========================================================
    print("\n=== 5. BRUTE-FORCE DELTA CHECKS (1,000 RANDOM + 200 <=12H AFTER GAP, seed=42) ===")
    # Build plain-Python lookup from cleaned df (before dropping NaNs)
    df_sorted_h = df.sort_values(["HARPNUM", "T_REC_TAI_dt"]).reset_index(drop=True)
    harp_series = {}
    for h, grp in df_sorted_h.groupby("HARPNUM"):
        recs = []
        for _, r in grp.iterrows():
            d = {c: float(r[c]) for c in BASE_17}
            if d["USFLUX"] != 0 and not np.isnan(d["USFLUX"]):
                d["HELICITY_per_FLUX"] = d["TOTUSJH"] / d["USFLUX"]
                d["VERT_CURRENT_per_FLUX"] = d["TOTUSJZ"] / d["USFLUX"]
            else:
                d["HELICITY_per_FLUX"] = np.nan
                d["VERT_CURRENT_per_FLUX"] = np.nan
            recs.append((r["T_REC_TAI_dt"], d))
        harp_series[int(h)] = recs

    excl_ranges = [(pd.Timestamp(w["start_utc"]), pd.Timestamp(w["end_utc"])) for _, w in excl_df.iterrows()]
    harp_to_ars = {int(h): set(g["AR"].astype(int).tolist()) for h, g in union_map.groupby("HARPNUM")}
    mx_list = [(r["event_starttime"], int(r["ar_noaanum"])) for _, r in fl_mx.iterrows()]

    # Find rows in clean_df within 12h after a gap (>12 min)
    gap_times_by_harp = {int(h): np.sort(g["T_REC_TAI_dt"].values.astype("datetime64[ns]")) for h, g in gap_rows.groupby("HARPNUM")}
    post_gap_flags = np.zeros(len(clean_df), dtype=bool)
    t_tai_arr = clean_df["T_REC_TAI_dt"].values.astype("datetime64[ns]")
    d12_ns = np.timedelta64(12, "h")
    for h, idx in clean_df.groupby("HARPNUM").groups.items():
        gt = gap_times_by_harp.get(int(h))
        if gt is not None:
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            ts = t_tai_arr[idx_arr]
            # Find latest gap_time <= ts
            pos_g = np.searchsorted(gt, ts, side="right") - 1
            valid_g = pos_g >= 0
            hit = np.zeros(len(idx_arr), dtype=bool)
            hit[valid_g] = (ts[valid_g] - gt[pos_g[valid_g]]) <= d12_ns
            post_gap_flags[idx_arr] = hit

    n_post_gap_pool = int(post_gap_flags.sum())
    print(f"Pool of clean rows within <=12h after a gap (>12m): {n_post_gap_pool}")

    samp_1000 = clean_df.sample(n=1000, random_state=42)
    samp_200 = clean_df[post_gap_flags].sample(n=200, random_state=42)

    d6, d12, tol6 = pd.Timedelta(hours=6), pd.Timedelta(hours=12), pd.Timedelta(minutes=6)
    for sname, samp in [("1,000 random records (seed 42)", samp_1000), ("200 within 12h after gap (seed 42)", samp_200)]:
        mismatches = []
        for idx, row in samp.iterrows():
            h = int(row["HARPNUM"])
            t_tai = row["T_REC_TAI_dt"]
            t_utc = row["T_REC"]
            recs = harp_series[h]
            cur_v = p6_v = p12_v = None
            t6_trg, t12_trg = t_tai - d6, t_tai - d12
            for ts, vals in recs:
                if ts == t_tai:
                    cur_v = vals
                if (t6_trg - tol6) <= ts <= t6_trg:
                    p6_v = vals
                if (t12_trg - tol6) <= ts <= t12_trg:
                    p12_v = vals
            if cur_v is None or p6_v is None or p12_v is None:
                mismatches.append((idx, h, t_tai, "missing"))
                continue
            for c in BASE_17 + RATIO_FEATURES:
                if not np.isclose(row[c], cur_v[c], rtol=1e-12, atol=1e-15):
                    mismatches.append((idx, h, t_tai, f"val_{c}"))
            for c in DELTA_SOURCES:
                if not np.isclose(row[f"{c}_d6h"], cur_v[c] - p6_v[c], rtol=1e-12, atol=1e-15):
                    mismatches.append((idx, h, t_tai, f"d6_{c}"))
                if not np.isclose(row[f"{c}_d12h"], cur_v[c] - p12_v[c], rtol=1e-12, atol=1e-15):
                    mismatches.append((idx, h, t_tai, f"d12_{c}"))
            if bool(row["excluded_label_window"]) != any(a <= t_utc <= b for a, b in excl_ranges):
                mismatches.append((idx, h, t_tai, "excl"))
            ar_set = harp_to_ars.get(h, set())
            if int(row["prior_mx_flares"]) != (sum(1 for et, ar in mx_list if ar in ar_set and et < t_utc) if ar_set else 0):
                mismatches.append((idx, h, t_tai, "prior"))
        print(f"  {sname}: checked={len(samp)}, mismatches={len(mismatches)}")
        assert len(mismatches) == 0, f"Mismatches in {sname}: {mismatches[:5]}"

    # =========================================================
    # 6. LINEAGE TABLE & 46 NEW HARPs CONTRIBUTION
    # =========================================================
    print("\n=== 6. LINEAGE TABLE ===")
    excl_lab = df[df["excluded_label_window"]]
    feat_excl = clean_df[clean_df["excluded_label_window"]]
    usable = clean_df[~clean_df["excluded_label_window"]]

    stages = [
        ("raw (raw_sharp_fill)", n_raw, pos_raw, harps_raw, fharps_raw),
        ("labeled (labeled_dataset_full)", len(df), int(df["flare"].sum()), df["HARPNUM"].nunique(), df.loc[df["flare"] == 1, "HARPNUM"].nunique()),
        ("excluded (in labeled)", len(excl_lab), int(excl_lab["flare"].sum()), excl_lab["HARPNUM"].nunique(), excl_lab.loc[excl_lab["flare"] == 1, "HARPNUM"].nunique()),
        ("excluded (in features)", len(feat_excl), int(feat_excl["flare"].sum()), feat_excl["HARPNUM"].nunique(), feat_excl.loc[feat_excl["flare"] == 1, "HARPNUM"].nunique()),
        ("features (features_dataset_full)", len(clean_df), int(clean_df["flare"].sum()), clean_df["HARPNUM"].nunique(), clean_df.loc[clean_df["flare"] == 1, "HARPNUM"].nunique()),
        ("usable (!excluded in features)", len(usable), int(usable["flare"].sum()), usable["HARPNUM"].nunique(), usable.loc[usable["flare"] == 1, "HARPNUM"].nunique()),
    ]
    for s_name, r_c, p_c, h_c, fh_c in stages:
        print(f"  {s_name:34s} | rows={r_c:7d} | pos={p_c:5d} | HARPs={h_c:4d} | flaring_HARPs={fh_c:2d}")

    print("\n=== 46 NEW HARPs CONTRIBUTION ===")
    for lbl, sub in [("labeled_dataset_full", df), ("features_dataset_full", clean_df), ("usable (!excluded)", usable)]:
        s46 = sub[sub["HARPNUM"].isin(new_46_harps)]
        print(f"  {lbl:22s}: rows={len(s46):5d}, positives={int(s46['flare'].sum())}, "
              f"unique_harps={s46['HARPNUM'].nunique()}, flaring_harps={s46.loc[s46['flare']==1,'HARPNUM'].nunique()}")


if __name__ == "__main__":
    main()
