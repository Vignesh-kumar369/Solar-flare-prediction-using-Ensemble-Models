import os
import joblib
import pyarrow.parquet as pq
import pandas as pd

BASE = r"c:\Users\uav18\Desktop\viki\ML Course"

# 1. Inspect clean_leakfree_comparison_bundle.joblib
bundle_path = os.path.join(BASE, "clean_leakfree_comparison_bundle.joblib")
bundle = joblib.load(bundle_path)
print("Bundle type:", type(bundle))
if isinstance(bundle, dict):
    print("Bundle keys:", list(bundle.keys()))
    for k in ("features", "feature_names", "selected_features", "cols", "columns"):
        if k in bundle:
            print(f"Found {k} (len={len(bundle[k])}):")
            for i, f in enumerate(bundle[k], 1):
                print(f"  {i:2d}. {f}")
    # Also check nested dicts/models if needed
    for k, v in bundle.items():
        if isinstance(v, (list, tuple)) and len(v) == 55:
            print(f"List key '{k}' (len=55):", v)
        elif hasattr(v, "feature_names_in_"):
            print(f"Key '{k}' feature_names_in_ (len={len(v.feature_names_in_)}):", list(v.feature_names_in_))
elif hasattr(bundle, "feature_names_in_"):
    print("feature_names_in_:", list(bundle.feature_names_in_))

# 2. Inspect intermediate_deltas_ratios.parquet schema & sample rows
idr_path = os.path.join(BASE, "intermediate_deltas_ratios.parquet")
pf_idr = pq.ParquetFile(idr_path)
print(f"\nintermediate_deltas_ratios.parquet: rows={pf_idr.metadata.num_rows}, cols={pf_idr.metadata.num_columns}")
print("Columns:", pf_idr.schema_arrow.names)
idr_sample = pd.read_parquet(idr_path).dropna().head(5)
print("Sample non-null rows (selected cols):")
print(idr_sample.iloc[:3].to_string())

# 3. Inspect final_arsenal_300_features_OPTIMIZED_updated.parquet schema & key cols
old_path = os.path.join(BASE, "final_arsenal_300_features_OPTIMIZED_updated.parquet")
pf_old = pq.ParquetFile(old_path)
print(f"\nfinal_arsenal_300_features_OPTIMIZED_updated.parquet: rows={pf_old.metadata.num_rows}, cols={pf_old.metadata.num_columns}")
old_cols = pf_old.schema_arrow.names
print("First 30 cols:", old_cols[:30])
print("Time/ID/delta cols sample:", [c for c in old_cols if any(x in c for x in ["T_REC", "HARP", "delta", "6h", "12h", "ratio"])][:40])
