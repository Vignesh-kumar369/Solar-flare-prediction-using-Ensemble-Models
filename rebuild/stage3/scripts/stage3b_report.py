import argparse
import json


def fmt(v, d=3):
    if v is None:
        return "N/A"
    return f"{v:.{d}f}"


def generate_report(results_path: str, out_md_path: str):
    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    cfg = res["config"]
    tun = res["tuning"]
    pb = res["protocol_b"]
    pa = res["protocol_a"]
    tim = res["timings_sec"]
    edges = res["edge_thresholds"]
    noise = res["noise_check_protocol_b"]

    lines = []
    lines.append("# Stage 3 Evaluation Report")
    lines.append("")
    lines.append(f"**Source:** `{results_path}` (`grouping={cfg['grouping']}`)")
    ds = cfg["dataset_summary"]
    lines.append(
        f"**Dataset:** `{ds['rows']:,}` usable rows, `{ds['positives']:,}` positives, "
        f"`{ds['harps']:,}` HARPs (`{ds['n_components']:,}` components), "
        f"`{ds['flaring_harps']}` flaring HARPs (`{ds['flaring_groups']}` flaring groups), `{cfg['n_features']}` model features"
    )
    lines.append(
        f"**Parallelism & Wall Time:** `{cfg['system']['workers']}` workers × `{cfg['system']['threads_per_worker']}` threads/worker "
        f"(`cpu_count={cfg['system']['cpu_count']}`, `RAM={cfg['system']['total_ram_gb']} GB`, XGBoost fixed `nthread={cfg['xgb_threads']}`, BRF tune `n_jobs={cfg['brf_tune_threads']}`); "
        f"total wall time **`{tim['total_wall']:.2f} s` (`{tim['total_wall']/60:.2f} min`)**"
    )
    lines.append("")

    lines.append("## 1. Seeds, Threshold Grid & Tuned Hyperparameters")
    lines.append(f"- Optuna TPE seed: `{cfg['optuna_seed']}`, trials/model: `{cfg['n_optuna_trials']}`, inner CV: `{cfg['inner_cv_folds']}-fold StratifiedGroupKFold(seed={cfg['inner_cv_seed']}, groups={cfg['grouping']})`")
    lines.append(f"- Threshold grid: `{len(cfg['threshold_grid'])}` points (`[{cfg['threshold_grid_min']}, {cfg['threshold_grid_max']}]`, step `0.005` below `0.05` and `0.01` above, maximizing OOF TSS)")
    lines.append(f"- Protocol A repeats: `{cfg['protocol_a_repeats']}` × `{cfg['protocol_a_n_splits']}` folds (`{len(pa['folds'])}` outer folds)")
    lines.append(f"- Bootstrap resamples: `{cfg['bootstrap_resamples']}` over test HARPs, seed `{cfg['bootstrap_seed']}`")
    lines.append(f"- **Tuned XGBoost** (inner mean AP `{fmt(tun['xgb_best_inner_ap'], 4)}`): `{tun['xgb_best_params']}`")
    lines.append(f"- **Tuned BRF** (inner mean AP `{fmt(tun['brf_best_inner_ap'], 4)}`): `{tun['brf_best_params']}`")
    lines.append("")

    # Protocol B
    spB = pb["split"]
    first_m_b = next(iter(pb["metrics"].values()))
    lines.append("## 2. Protocol B (Chronological Split)")
    lines.append(f"- Train: `{spB['train_rows']:,}` rows, `{spB['train_pos']:,}` pos (`{spB['train_pos']/spB['train_rows']*100:.3f}%`), `{spB['train_harps']:,}` HARPs, `{spB['train_flaring_harps']}` flaring HARPs")
    lines.append(f"- Test: `{spB['test_rows']:,}` rows, `{spB['test_pos']:,}` pos (prevalence `{fmt(first_m_b['prevalence']*100, 3)}%`), `{spB['test_harps']:,}` HARPs, `{spB['test_flaring_harps']}` flaring HARPs (dropped: `{spB['dropped_rows']:,}` rows)")
    if spB["test_flaring_harps"] < 15:
        lines.append(f"> **WARNING:** Test set has fewer than 15 flaring HARPs (`{spB['test_flaring_harps']}`).")
    lines.append("")
    lines.append("| Model | Thr | TSS [95% CI] | Recall | FPR | Precision | ROC AUC | AP | Brier |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    boot_iv = pb["bootstrap"]["tss_intervals"]
    for m, md in pb["metrics"].items():
        ci = boot_iv[m]["ci95"]
        lines.append(
            f"| `{m}` | {fmt(md['threshold'], 3) if md['threshold'] is not None else 'N/A'} | {fmt(md['tss'])} [{fmt(ci[0])}, {fmt(ci[1])}] | "
            f"{fmt(md['recall'])} | {fmt(md['fpr'])} | {fmt(md['precision'])} | "
            f"{fmt(md['roc_auc'])} | {fmt(md['average_precision'])} | {fmt(md['brier'], 4)} |"
        )
    lines.append("")
    lines.append(f"**Bootstrap (`{pb['bootstrap']['n_valid']}` valid / `{pb['bootstrap']['n_skipped']}` skipped for 0 positives or 0 negatives) Paired TSS Differences:**")
    for pname, pdiff in pb["bootstrap"]["paired_differences"].items():
        ci = pdiff["ci95"]
        sig = "excludes 0" if pdiff["excludes_zero"] else "includes 0 (no rank claim)"
        lines.append(f"- `{pname}`: `{fmt(pdiff['mean'])}` [95% CI: `{fmt(ci[0])}`, `{fmt(ci[1])}`] — {sig}")
    lines.append("")

    # Protocol A
    lines.append(f"## 3. Protocol A (`{len(pa['folds'])}` Outer Folds — Not Independent; Optimistic Note)")
    lines.append("- *Note:* Protocol A outer folds contain 2014 training rows that Protocol B hyperparameter tuning already saw, so Protocol A metrics may be slightly optimistic for both tuned XGBoost and BRF. Furthermore, the repeated CV folds share training/test rows and are **not independent**.")
    lines.append("")
    lines.append("| Model | TSS Mean (SD) [Min, Max] | Recall Mean | FPR Mean | Precision Mean | ROC AUC Mean | AP Mean | Brier Mean | TSS Diff vs Persistence Mean (SD) [Min, Max] |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m, ad in pa["aggregate"].items():
        ts = ad["tss"]
        dfp = ad["tss_diff_vs_persistence"]
        lines.append(
            f"| `{m}` | {fmt(ts['mean'])} ({fmt(ts['sd'])}) [{fmt(ts['min'])}, {fmt(ts['max'])}] | "
            f"{fmt(ad['recall']['mean'])} | {fmt(ad['fpr']['mean'])} | {fmt(ad['precision']['mean'])} | "
            f"{fmt(ad.get('roc_auc', {}).get('mean'))} | {fmt(ad.get('average_precision', {}).get('mean'))} | {fmt(ad['brier']['mean'], 4)} | "
            f"{fmt(dfp['mean'])} ({fmt(dfp['sd'])}) [{fmt(dfp['min'])}, {fmt(dfp['max'])}] |"
        )
    lines.append("")
    models_a = list(pa["aggregate"].keys())
    lines.append("### Protocol A Connected-Group Counts & Per-Fold TSS (Δp = Diff vs `persistence`)")
    lines.append("| Repeat | Fold | Test Groups | Flaring HARPs | Flaring Groups | Test Prev (%) | " + " | ".join(f"`{m}` TSS (Δp)" for m in models_a) + " |")
    lines.append("|---:|---:|---:|---:|---:|---:|" + "|".join(["---:"] * len(models_a)) + "|")
    for fobj in pa["folds"]:
        fm = fobj["metrics"]
        ref_m = fm["persistence"]
        cells = [f"{fmt(fm[m]['tss'])} ({fm[m]['tss'] - ref_m['tss']:+.3f})" for m in models_a]
        lines.append(
            f"| {fobj['repeat']} | {fobj['fold']} | {ref_m['n_groups']} | {ref_m['n_flaring_harps']} | "
            f"{ref_m['n_flaring_groups']} | {fmt(ref_m['prevalence']*100, 3)} | " + " | ".join(cells) + " |"
        )
    lines.append("")

    # Edge threshold counts
    lines.append("## 4. Edge-Threshold Counts (16 Tasks = 1 Protocol B + 15 Protocol A)")
    lines.append("| Model | Thresholded | Min Edge (`0.005`) | Max Edge (`0.95`) | Protocol B Edge | Protocol A Min | Protocol A Max |")
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for m, ed in edges.items():
        lines.append(
            f"| `{m}` | {ed['thresholded']} | {ed['n_min_edge']}/{ed['total_tasks']} | {ed['n_max_edge']}/{ed['total_tasks']} | "
            f"{ed['b_edge']} | {ed['a_min_edge']} | {ed['a_max_edge']} |"
        )
    lines.append("")

    # Noise check
    lines.append("## 5. Protocol B Noise Check (`random_state` & `nthread` Sensitivity)")
    lines.append("| Run | Model | Seed | Threads | Thr | ΔThr vs Main | TSS | ΔTSS vs Main | ROC AUC | AP |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for nr in noise:
        lines.append(
            f"| `{nr['label']}` | `{nr['model']}` | {nr['random_state']} | {nr['threads']} | "
            f"{fmt(nr['threshold'], 3)} | {nr['thr_diff_vs_main']:+.3f} | {fmt(nr['tss'], 4)} | {nr['tss_diff_vs_main']:+.4f} | "
            f"{fmt(nr['roc_auc'], 4)} | {fmt(nr['average_precision'], 4)} |"
        )
    lines.append("")

    # Diagnostics
    lines.append("## 6. Protocol B Diagnostics (Fixed Thresholds)")
    per_harp = pb["diagnostics"]["per_harp"]
    if per_harp:
        models_ph = list(per_harp.keys())
        n_harps_ph = len(per_harp[models_ph[0]])
        lines.append(f"### Per-HARP Recall ({n_harps_ph} Flaring Test HARPs)")
        lines.append("| HARPNUM | Positives | " + " | ".join(f"`{m}` TP (Rec)" for m in models_ph) + " |")
        lines.append("|---:|---:|" + "|".join(["---:"] * len(models_ph)) + "|")
        for i in range(n_harps_ph):
            hnum = per_harp[models_ph[0]][i]["HARPNUM"]
            pos_h = per_harp[models_ph[0]][i]["positives"]
            cells = [f"{per_harp[m][i]['tp']} ({fmt(per_harp[m][i]['recall'])})" for m in models_ph]
            lines.append(f"| {hnum} | {pos_h} | " + " | ".join(cells) + " |")
        lines.append("")

    for label, key in [("All Positives", "lead_time_all_positives"), ("First-Flare Positives Only (`prior_mx_flares == 0`)", "lead_time_first_flare_only")]:
        lines.append(f"### Lead-Time Recall ({label})")
        lines.append("| Model | 0-6h (pos/HARPs/rec) | 6-12h | 12-18h | 18-24h |")
        lines.append("|---|---|---|---|---|")
        for m, blist in pb["diagnostics"][key].items():
            cells = [f"{b['positives']}/{b['distinct_harps']}/{fmt(b['recall'])}" for b in blist]
            lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
        lines.append("")

    # What these results cannot support & timings
    lines.append("## 7. What These Results Cannot Support")
    lines.append("- **No causal claims:** Magnetic parameter associations and persistence priors reflect active-region evolution and solar cycle state, not causal flare triggers.")
    lines.append("- **No cross-solar-cycle generalization:** Evaluation spans 2014–2015 (Solar Cycle 24 peak/decline only); performance during solar minimum or Cycle 25 is untested.")
    lines.append("- **No operational NRT claim:** Labels rely on definitive JSOC `hmi.sharp_720s` and retrospective SWPC catalogs (excluding the Aug–Oct 2014 JSOC AR-mapping blackout) rather than real-time NRT telemetry.")
    lines.append("- **No ranking where paired CIs include zero:** Any model pair whose Protocol B bootstrap 95% CI for paired TSS difference includes `0` cannot be ranked as superior.")
    lines.append("- **Protocol A independence / tuning caveat:** Repeated CV folds are correlated and overlap Protocol B tuning rows.")
    lines.append("")
    lines.append(f"**Timings (s):** `{tim}`")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated report {out_md_path} from {results_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    generate_report(args.results, args.out)


if __name__ == "__main__":
    main()
