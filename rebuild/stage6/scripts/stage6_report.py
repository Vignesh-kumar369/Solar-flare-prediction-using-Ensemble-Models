import argparse
import json


def f3(v):
    return "N/A" if v is None else f"{v:.3f}"


def fmt_sci(v):
    return f"{v:.3e}"


def render_population_section(pop_title: str, pop: dict, models: list[str]) -> list[str]:
    s = pop["summary"]
    m_map = pop["metrics"]
    pdiffs = pop["paired_tss_differences"]
    rk = pop["paired_rank_metrics_xgb_minus_brf"]
    reg = pop["region_first_row_auc"]
    wh = pop["restricted_first_flare_within_harp_auc"]

    lines = []
    lines.append(f"## {pop_title}")
    lines.append(
        f"- **Sample:** `{s['rows']:,}` rows, `{s['positives']:,}` pos, `{s['negatives']:,}` neg "
        f"(prev `{s['prevalence']*100:.3f}%`), `{s['harps']}` HARPs (`{s['flaring_harps']}` flaring / `{s['non_flaring_harps']}` non-flaring); "
        f"bootstrap: `{s['n_boot']}` draws, `{s['n_boot_skipped']}` skipped."
    )
    lines.append("")
    lines.append("### Model Metrics (Point Estimate [95% HARP-Bootstrap Percentile CI])")
    lines.append("| Model | Thr | TSS [95% CI] | Recall [95% CI] | FPR [95% CI] | Precision [95% CI] |")
    lines.append("|---|---:|---|---|---|---|")
    for m in models:
        x = m_map[m]
        if m == "usflux_tuned":
            thr_s = fmt_sci(x["threshold"])
        elif x["threshold"] is None:
            thr_s = "N/A"
        else:
            thr_s = f"{x['threshold']:.2f}"
        lines.append(
            f"| `{m}` | {thr_s} | {f3(x['tss'])} [{f3(x['tss_ci95'][0])}, {f3(x['tss_ci95'][1])}] | "
            f"{f3(x['recall'])} [{f3(x['recall_ci95'][0])}, {f3(x['recall_ci95'][1])}] | "
            f"{f3(x['fpr'])} [{f3(x['fpr_ci95'][0])}, {f3(x['fpr_ci95'][1])}] | "
            f"{f3(x['precision'])} [{f3(x['precision_ci95'][0])}, {f3(x['precision_ci95'][1])}] |"
        )
    lines.append("")

    lines.append("### Paired TSS Differences (Point Difference [95% HARP-Bootstrap Percentile CI])")
    lines.append("| Comparison | Point Diff | 95% CI | Excludes 0 |")
    lines.append("|---|---:|---|---:|")
    for pname, pv in pdiffs.items():
        lines.append(f"| `{pname}` | {pv['point_diff']:+.3f} | [{pv['ci95'][0]:+.3f}, {pv['ci95'][1]:+.3f}] | {pv['excludes_zero']} |")
    lines.append("")

    ra = rk["roc_auc"]
    ap = rk["average_precision"]
    lines.append("### Paired Ranking Metrics (`xgboost` minus `brf`)")
    lines.append(
        f"- **ROC AUC:** `xgboost` `{f3(ra['xgboost'])}` [{f3(ra['xgboost_ci95'][0])}, {f3(ra['xgboost_ci95'][1])}] | "
        f"`brf` `{f3(ra['brf'])}` [{f3(ra['brf_ci95'][0])}, {f3(ra['brf_ci95'][1])}] | "
        f"diff `{ra['xgboost_minus_brf']:+.3f}` [{ra['xgboost_minus_brf_ci95'][0]:+.3f}, {ra['xgboost_minus_brf_ci95'][1]:+.3f}] (excludes 0: `{ra['excludes_zero']}`)"
    )
    lines.append(
        f"- **Average Precision:** `xgboost` `{f3(ap['xgboost'])}` [{f3(ap['xgboost_ci95'][0])}, {f3(ap['xgboost_ci95'][1])}] | "
        f"`brf` `{f3(ap['brf'])}` [{f3(ap['brf_ci95'][0])}, {f3(ap['brf_ci95'][1])}] | "
        f"diff `{ap['xgboost_minus_brf']:+.3f}` [{ap['xgboost_minus_brf_ci95'][0]:+.3f}, {ap['xgboost_minus_brf_ci95'][1]:+.3f}] (excludes 0: `{ap['excludes_zero']}`)"
    )
    lines.append("")

    lines.append(f"### Region-Level Descriptive AUC at Each HARP's First Usable Row (`{reg['n_harps']}` HARPs, `{reg['n_flaring_harps']}` flaring, skipped=`{reg['n_boot_skipped']}`)")
    for p_name, pv in reg["predictors"].items():
        lines.append(f"- `{p_name}`: `{f3(pv['auc'])}` [95% CI: `{f3(pv['ci95'][0])}`, `{f3(pv['ci95'][1])}`]")
    lines.append("")

    n_el = wh["n_eligible_harps"]
    lines.append(f"### Restricted First-Flare Within-HARP AUC (`{n_el}` Eligible HARPs with `>=20` `prior_mx_flares==0` pos & `>=20` `>24h` pre-1st-pos neg)")
    lines.append("| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs > 0.7 |")
    lines.append("|---|---|---:|---:|")
    for p_name, wv in wh["summary"].items():
        lines.append(
            f"| `{p_name}` | {f3(wv['mean'])} [{f3(wv['ci95'][0])}, {f3(wv['ci95'][1])}] | {f3(wv['median'])} | "
            f"{wv['count_gt_0_7']}/{n_el} ({f3(wv['share_gt_0_7'])}) |"
        )
    lines.append("")
    lines.append("- **Paired within-HARP AUC differences:** " + " | ".join(
        f"`{k}`: `{v['point_mean_diff']:+.3f}` [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] (excludes 0: `{v['excludes_zero']}`, wins `{v['n_wins']}/{v['n_harps']}`)"
        for k, v in wh["paired_differences"].items()
    ))
    lines.append("")
    return lines


def generate_stage6_report(json_path: str, out_md_path: str, log_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    ar_chk = d["ar_disjoint_check"]
    tu = d["tuned_usflux_baseline"]
    models = d["model_order"]
    figs = d["figures"]

    lines = []
    lines.append("# Stage 6 Report — Consolidated Protocol B Comparison (All Rows & `has_ar == True`)")
    lines.append("")
    lines.append(
        f"**Input:** `stage6_results.json` (log: `{log_name}`; `2,000` HARP-bootstrap draws, `seed=0`). "
        f"**Disjoint AR Check:** Train ARs `{ar_chk['train_ars']}`, Test ARs `{ar_chk['test_ars']}`, Overlap `{ar_chk['overlap_ars']}`."
    )
    lines.append(
        f"**Tuned USFLUX Baseline:** `{tu['n_quantiles']}` training quantiles (`{tu['quantile_min']:.2f}..{tu['quantile_max']:.2f}`), "
        f"selected quantile `{tu['selected_quantile']:.3f}`, threshold `{fmt_sci(tu['threshold_maxwell'])}` (train TSS `{f3(tu['train_tss'])}`)."
    )
    lines.append("")
    lines.extend(render_population_section("Population A: All Test Rows", d["populations"]["all_test_rows"], models))
    lines.extend(render_population_section("Population B: `has_ar == True` Test Rows Only", d["populations"]["has_ar_true_only"], models))
    lines.append("## Figures (Fixed Per-Model Color Mapping)")
    lines.append(f"- Palette: `{d['model_colors']}`")
    lines.append(f"- Files: `{figs['harp_timelines']}`, `{figs['roc_curves']}`, `{figs['pr_curves']}`.")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_md_path} ({len(lines)} lines) from {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default="stage6_analyze.log")
    args = p.parse_args()
    generate_stage6_report(args.results, args.out, args.log_name)


if __name__ == "__main__":
    main()
