import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"
LAB_OLD_PATH = os.path.join(BASE, "rebuild", "labeled_dataset.parquet")
LAB_FULL_PATH = os.path.join(BASE, "rebuild", "labeled_dataset_full.parquet")
FEAT_FULL_PATH = os.path.join(BASE, "rebuild", "features_dataset_full.parquet")
BUNDLE_PATH = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")

bundle_feats = list(joblib.load(BUNDLE_PATH)["features"])
assert len(bundle_feats) == 55

# Load usable rows from features_dataset_full.parquet
feat_all = pd.read_parquet(FEAT_FULL_PATH)
usable = feat_all[feat_all["excluded_label_window"] == False].copy().reset_index(drop=True)

assert len(usable) == 713269, f"Expected 713269 usable rows, got {len(usable)}"
assert int(usable["flare"].sum()) == 18984, f"Expected 18984 positives, got {usable['flare'].sum()}"
assert int(usable["HARPNUM"].nunique()) == 1203, f"Expected 1203 HARPs, got {usable['HARPNUM'].nunique()}"
assert int(usable.loc[usable["flare"] == 1, "HARPNUM"].nunique()) == 71
assert np.isfinite(usable[bundle_feats].values).all(), "Found NaN/inf in 55 features!"

non_model = {"prior_mx_flares", "flare", "classification", "HARPNUM", "NOAA_AR", "NOAA_ARS",
             "T_REC", "T_REC_TAI", "T_REC_TAI_dt", "excluded_label_window"}
assert len(set(bundle_feats) & non_model) == 0, f"Forbidden column in model features: {set(bundle_feats) & non_model}"
print("INPUT ASSERTIONS PASSED: 713,269 usable rows, 18,984 positives, 1,203 HARPs, 71 flaring HARPs, 55 finite features.")

# =========================================================
# PART 0d: CHECK LONGITUDE / CMD COLUMNS
# =========================================================
print("\n=== PART 0d: COLUMN INVENTORY (LONGITUDE / CMD CHECK) ===")
print("Columns in features_dataset_full.parquet:", list(feat_all.columns))
lon_cols = [c for c in feat_all.columns if any(k in c.upper() for k in ("LON", "CMD", "HG", "CRLT", "CRLN"))]
print("Longitude/CMD columns found:", lon_cols)

# =========================================================
# PART 0b: USFLUX == 0 CHARACTERIZATION IN labeled_dataset_full.parquet
# =========================================================
print("\n=== PART 0b: USFLUX == 0 IN labeled_dataset_full.parquet ===")
lab_full = pd.read_parquet(LAB_FULL_PATH, columns=["T_REC", "T_REC_TAI", "HARPNUM", "USFLUX", "flare"])
lab_full = lab_full.sort_values(["HARPNUM", "T_REC_TAI"]).reset_index(drop=True)
blank_mask = lab_full["USFLUX"] == 0.0
n_blank = int(blank_mask.sum())
print(f"Total USFLUX == 0 rows: {n_blank} / {len(lab_full)} ({100.0*n_blank/len(lab_full):.2f}%)")
print(f"Positives among USFLUX == 0 rows: {int(lab_full.loc[blank_mask, 'flare'].sum())}")

lab_full["year"] = lab_full["T_REC"].dt.year
lab_full["month"] = lab_full["T_REC"].dt.to_period("M").astype(str)
print("\nUSFLUX == 0 counts by year:")
print(lab_full.loc[blank_mask, "year"].value_counts().sort_index().to_string())
print("\nUSFLUX == 0 counts by month (2014-01 to 2015-12):")
m_tbl = lab_full.groupby("month").agg(
    total=("USFLUX", "size"),
    blank=("USFLUX", lambda s: int((s == 0.0).sum())),
)
m_tbl["blank_pct"] = (100.0 * m_tbl["blank"] / m_tbl["total"]).round(2)
print(m_tbl.to_string())

# First or last 10% of their HARP's records
lab_full["harp_pos"] = lab_full.groupby("HARPNUM").cumcount()
lab_full["harp_len"] = lab_full.groupby("HARPNUM")["HARPNUM"].transform("size")
frac = lab_full["harp_pos"] / lab_full["harp_len"]
edge10 = (lab_full["harp_pos"] < 0.10 * lab_full["harp_len"]) | (lab_full["harp_pos"] >= 0.90 * lab_full["harp_len"])
blank_edge10 = int((blank_mask & edge10).sum())
print(f"\nShare of USFLUX==0 rows in first or last 10% of their HARP's records: {blank_edge10} / {n_blank} ({100.0*blank_edge10/n_blank:.2f}%)")
# Also check strictly first or last 10% by index
first10 = lab_full["harp_pos"] < 0.10 * lab_full["harp_len"]
last10 = lab_full["harp_pos"] >= 0.90 * lab_full["harp_len"]
print(f"  First 10%: {int((blank_mask & first10).sum())} ({100.0*(blank_mask & first10).sum()/n_blank:.2f}%), "
      f"Last 10%: {int((blank_mask & last10).sum())} ({100.0*(blank_mask & last10).sum()/n_blank:.2f}%)")

harp_blank_frac = lab_full.groupby("HARPNUM").agg(n=("USFLUX", "size"), nb=("USFLUX", lambda s: int((s == 0.0).sum())))
harp_blank_frac["frac"] = harp_blank_frac["nb"] / harp_blank_frac["n"]
gt_half = harp_blank_frac[harp_blank_frac["frac"] > 0.5]
print(f"HARPs with >50% of their rows blank (USFLUX==0): {len(gt_half)} / {len(harp_blank_frac)} "
      f"(total rows in those HARPs={int(gt_half['n'].sum())}, blank={int(gt_half['nb'].sum())})")

# Old keys vs new keys blank frames
lab_old = pd.read_parquet(LAB_OLD_PATH, columns=["HARPNUM", "T_REC_TAI", "USFLUX"])
old_keys = set(zip(lab_old["HARPNUM"], lab_old["T_REC_TAI"]))
is_old_key = pd.Series(list(zip(lab_full["HARPNUM"], lab_full["T_REC_TAI"])), index=lab_full.index).isin(old_keys)
n_old_check = int(is_old_key.sum())
n_new_check = int((~is_old_key).sum())
assert n_old_check == 686012 and n_new_check == 436413
old_blank = int((blank_mask & is_old_key).sum())
new_blank = int((blank_mask & (~is_old_key)).sum())
print(f"Old 686,012 keys that are blank (USFLUX==0): {old_blank} ({100.0*old_blank/n_old_check:.3f}%)")
print(f"New 436,413 keys that are blank (USFLUX==0): {new_blank} ({100.0*new_blank/n_new_check:.2f}%)")

# =========================================================
# PART 0c: POSITIVES PER FLARING HARP & BY FIRST-RECORD YEAR
# =========================================================
print("\n=== PART 0c: FLARING HARP CONCENTRATION & FIRST-RECORD YEAR ===")
harp_first_utc = lab_full.groupby("HARPNUM")["T_REC"].min().rename("first_t_rec")

# Usable features_dataset_full
pos_per_fh_u = usable[usable["flare"] == 1].groupby("HARPNUM").size().sort_values(ascending=False)
top5_u = pos_per_fh_u.head(5)
print(f"Usable flaring HARPs ({len(pos_per_fh_u)}): positives/HARP min={int(pos_per_fh_u.min())}, "
      f"median={pos_per_fh_u.median():.1f}, max={int(pos_per_fh_u.max())}")
print(f"Top 5 flaring HARPs share of all usable positives ({int(usable['flare'].sum())}): "
      f"{int(top5_u.sum())} ({100.0*top5_u.sum()/usable['flare'].sum():.2f}%)")
print("Top 5 flaring HARPs (usable):")
for h, c in top5_u.items():
    print(f"  HARP {h} (first={harp_first_utc[h]}): {c} positives")

fh_years_u = harp_first_utc.loc[pos_per_fh_u.index].dt.year.value_counts().sort_index()
print(f"Usable flaring HARPs by year of first record in labeled_dataset_full: {fh_years_u.to_dict()}")

# Also check labeled_dataset_full (73 flaring HARPs)
pos_per_fh_l = lab_full[lab_full["flare"] == 1].groupby("HARPNUM").size().sort_values(ascending=False)
fh_years_l = harp_first_utc.loc[pos_per_fh_l.index].dt.year.value_counts().sort_index()
print(f"Labeled flaring HARPs ({len(pos_per_fh_l)}): min={int(pos_per_fh_l.min())}, median={pos_per_fh_l.median():.1f}, max={int(pos_per_fh_l.max())}, "
      f"top5={int(pos_per_fh_l.head(5).sum())} ({100.0*pos_per_fh_l.head(5).sum()/pos_per_fh_l.sum():.2f}%), by_year={fh_years_l.to_dict()}")

# =========================================================
# PROTOCOLS A & B SPLIT TABLES ON FULL USABLE DATA
# =========================================================
print("\n=== PROTOCOL B (CHRONOLOGICAL SPLIT) ON FULL USABLE DATA ===")
usable["harp_first_utc"] = usable["HARPNUM"].map(harp_first_utc)
cutoff_2015 = pd.Timestamp("2015-01-01 00:00:00")
train_end_cutoff = pd.Timestamp("2014-12-30 00:00:00")

test_mask_B = usable["harp_first_utc"] >= cutoff_2015
train_mask_B = (usable["harp_first_utc"] < cutoff_2015) & (usable["T_REC"] < train_end_cutoff)
drop_mask_B = ~(test_mask_B | train_mask_B)

trB = usable[train_mask_B]
teB = usable[test_mask_B]
drB = usable[drop_mask_B]

assert len(set(trB["HARPNUM"].unique()) & set(teB["HARPNUM"].unique())) == 0
assert trB["T_REC"].max() < teB["T_REC"].min()

print(f"Train B: rows={len(trB)}, pos={int(trB['flare'].sum())} ({100.0*trB['flare'].mean():.3f}%), "
      f"HARPs={trB['HARPNUM'].nunique()}, flaring_HARPs={trB.loc[trB['flare']==1,'HARPNUM'].nunique()}, "
      f"T_REC=[{trB['T_REC'].min()} .. {trB['T_REC'].max()}]")
print(f"Test  B: rows={len(teB)}, pos={int(teB['flare'].sum())} ({100.0*teB['flare'].mean():.3f}%), "
      f"HARPs={teB['HARPNUM'].nunique()}, flaring_HARPs={teB.loc[teB['flare']==1,'HARPNUM'].nunique()}, "
      f"T_REC=[{teB['T_REC'].min()} .. {teB['T_REC'].max()}]")
print(f"Dropped: rows={len(drB)}, pos={int(drB['flare'].sum())}, HARPs={drB['HARPNUM'].nunique()}, "
      f"flaring_HARPs={drB.loc[drB['flare']==1,'HARPNUM'].nunique()}")
if teB.loc[teB["flare"] == 1, "HARPNUM"].nunique() < 15:
    print(f"WARNING: Protocol B test set has FEWER than 15 flaring HARPs ({teB.loc[teB['flare']==1,'HARPNUM'].nunique()})!")

print("\n=== PROTOCOL A (3x5 = 15 OUTER FOLDS StratifiedGroupKFold) ON FULL USABLE DATA ===")
X_dummy = np.zeros((len(usable), 1), dtype=np.int8)
y_all = usable["flare"].values
g_all = usable["HARPNUM"].values

fold_rows = []
for r in (0, 1, 2):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
    for f_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X_dummy, y_all, g_all)):
        te_sub = usable.iloc[te_idx]
        tr_sub = usable.iloc[tr_idx]
        fh_te = int(te_sub.loc[te_sub["flare"] == 1, "HARPNUM"].nunique())
        fh_tr = int(tr_sub.loc[tr_sub["flare"] == 1, "HARPNUM"].nunique())
        fold_rows.append({
            "repeat": r, "fold": f_idx,
            "train_rows": len(tr_sub), "train_pos": int(tr_sub["flare"].sum()), "train_fl_harps": fh_tr,
            "test_rows": len(te_sub), "test_pos": int(te_sub["flare"].sum()),
            "test_harps": int(te_sub["HARPNUM"].nunique()), "test_fl_harps": fh_te,
        })
fdf = pd.DataFrame(fold_rows)
print(fdf.to_string(index=False))
print(f"\nFlaring HARPs per test fold summary: min={fdf['test_fl_harps'].min()}, median={fdf['test_fl_harps'].median():.1f}, max={fdf['test_fl_harps'].max()}")
