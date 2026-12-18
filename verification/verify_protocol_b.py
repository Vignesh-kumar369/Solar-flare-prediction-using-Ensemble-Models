"""Independent recomputation of the Protocol B headline numbers.

Inputs (all small): protocol_b_test_rows.parquet, protocol_b_train_rows.parquet, results.json.
Needs: numpy>=2.0, pandas, pyarrow. No model code and no raw data are used.
Usage: python verify_protocol_b.py [--dir PATH]
"""
import argparse, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".")
args = ap.parse_args()
te = pd.read_parquet(os.path.join(args.dir, "protocol_b_test_rows.parquet"))
tr = pd.read_parquet(os.path.join(args.dir, "protocol_b_train_rows.parquet"))
res = json.load(open(os.path.join(args.dir, "results.json")))
M = res["protocol_b"]["metrics"]; B = res["protocol_b"]["bootstrap"]
models = list(M.keys())
y = te["flare"].values.astype(int); g = te["HARPNUM"].values
assert len(te) == 343573 and y.sum() == 7280

def rates(y, p):
    tp = ((y == 1) & (p == 1)).sum(); fp = ((y == 0) & (p == 1)).sum()
    return tp / (y == 1).sum(), fp / (y == 0).sum(), (tp / (tp + fp) if tp + fp else 0.0)

print("1. Point metrics from saved predictions vs results.json")
for m in models:
    r, f, p = rates(y, te[m + "_pred"].values.astype(int))
    assert abs((r - f) - M[m]["tss"]) < 1e-9, m
    print(f"   {m:22s} TSS {r - f:.4f}  recall {r:.3f}  FPR {f:.3f}  precision {p:.3f}  OK")

uh = np.unique(g); n = len(uh); ix = {h: i for i, h in enumerate(uh)}; ri = np.array([ix[h] for h in g])
pos = np.bincount(ri, weights=(y == 1), minlength=n); neg = np.bincount(ri, weights=(y == 0), minlength=n)

def counts(p):
    return (np.bincount(ri, weights=((y == 1) & (p == 1)), minlength=n),
            np.bincount(ri, weights=((y == 0) & (p == 1)), minlength=n))

preds = {m: te[m + "_pred"].values.astype(int) for m in models}
# one-parameter baseline: USFLUX threshold chosen on TRAINING rows only
yt, ut = tr["flare"].values, tr["USFLUX"].values
best = max(((((ut > t) & (yt == 1)).sum() / (yt == 1).sum()
             - ((ut > t) & (yt == 0)).sum() / (yt == 0).sum()), t)
           for t in np.quantile(ut, np.linspace(0.01, 0.99, 197)))
preds["usflux_tuned"] = (te["USFLUX"].values > best[1]).astype(int)
print(f"\n2. Tuned USFLUX threshold {best[1]:.4e} (train TSS {best[0]:.3f})")
C = {m: counts(p) for m, p in preds.items()}
rng = np.random.default_rng(0); S = {m: [] for m in preds}
for _ in range(2000):
    d = rng.integers(0, n, size=n); P = pos[d].sum(); N = neg[d].sum()
    for m in preds:
        S[m].append(C[m][0][d].sum() / P - C[m][1][d].sum() / N)
S = {m: np.array(v) for m, v in S.items()}
pt = {m: rates(y, p)[0] - rates(y, p)[1] for m, p in preds.items()}
ci = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))

print("\n3. Bootstrap intervals (2000 HARP resamples, seed 0) vs results.json")
for m in models:
    lo, hi = ci(S[m]); jl, jh = B["tss_intervals"][m]["ci95"]
    assert abs(lo - jl) < 1e-9 and abs(hi - jh) < 1e-9, m
    print(f"   {m:22s} TSS {pt[m]:.3f} [{lo:.3f}, {hi:.3f}]  OK")
lo, hi = ci(S["usflux_tuned"]); print(f"   usflux_tuned           TSS {pt['usflux_tuned']:.3f} [{lo:.3f}, {hi:.3f}]")

print("\n4. Paired TSS differences: POINT difference [percentile CI]")
for a, b in [("xgboost", "persistence"), ("brf", "persistence"), ("xgboost", "brf"),
             ("xgboost", "usflux_tuned"), ("brf", "usflux_tuned"), ("usflux_tuned", "persistence"),
             ("xgb_plus_prior", "xgboost"), ("xgb_no_lat", "xgboost")]:
    lo, hi = ci(S[a] - S[b])
    print(f"   {a}-{b:14s} {pt[a] - pt[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]")

def prep(sc):
    o = np.argsort(-sc, kind="stable"); s = sc[o]
    return o, np.where(np.r_[s[1:] != s[:-1], True])[0]

def ap_auc(o, ends, w):
    tp = np.cumsum((w * (y == 1))[o])[ends]; fp = np.cumsum((w * (y == 0))[o])[ends]
    rec = tp / tp[-1]; den = tp + fp
    prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
    return (np.sum(np.diff(np.r_[0, rec]) * prec),
            np.trapezoid(np.r_[0, rec], np.r_[0, fp / fp[-1]]))

pp = {m: prep(te[m + "_score"].values) for m in ("xgboost", "brf")}
w1 = np.ones(len(y)); a1 = ap_auc(*pp["xgboost"], w1); a2 = ap_auc(*pp["brf"], w1)
rng = np.random.default_rng(0); dA, dU = [], []
for _ in range(2000):
    d = rng.integers(0, n, size=n); w = np.bincount(d, minlength=n).astype(float)[ri]
    x1 = ap_auc(*pp["xgboost"], w); x2 = ap_auc(*pp["brf"], w); dA.append(x1[0] - x2[0]); dU.append(x1[1] - x2[1])
print("\n5. XGBoost minus BRF, ranking metrics (point [CI])")
print(f"   AP  {a1[0]:.3f} vs {a2[0]:.3f}  diff {a1[0] - a2[0]:+.3f} [{ci(dA)[0]:+.3f}, {ci(dA)[1]:+.3f}]")
print(f"   AUC {a1[1]:.3f} vs {a2[1]:.3f}  diff {a1[1] - a2[1]:+.3f} [{ci(dU)[0]:+.3f}, {ci(dU)[1]:+.3f}]")
print("\nAll assertions passed.")
