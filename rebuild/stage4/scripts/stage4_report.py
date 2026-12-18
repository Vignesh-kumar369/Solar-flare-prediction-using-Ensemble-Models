import argparse
import json


def f3(v):
    return "N/A" if v is None else f"{v:.3f}"


def generate_stage4_report(json_path: str, out_md_path: str, log_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    tb = d["test_b_summary"]
    models = list(d["false_alarm_locations"].keys())
    fal = d["false_alarm_locations"]
    hl = d["harp_level"]
    br = tb["negative_bucket_rows"]
    ev_sum = d["flare_events_summary"]
    ev_m = ev_sum["metrics"]
    figs = d["figures"]

    lines = []
    lines.append("# Stage 4 Report — Protocol B Error, HARP & Flare-Event Analysis")
    lines.append("")
    lines.append(
        f"**Input:** `stage4_results.json` (log: `{log_name}`; Test B: `{tb['rows']:,}` rows, "
        f"`{tb['positives']:,}` pos, `{tb['negatives']:,}` neg across `{tb['flaring_harps']}` flaring / `{tb['non_flaring_harps']}` non-flaring HARPs)"
    )
    lines.append("")

    # 1. False alarms & HARP-level detection
    lines.append("## 1. False-Alarm Locations & HARP-Level Detection")
    lines.append(
        f"- Negative row counts: non-flaring `{br['non_flaring_harps']:,}`; flaring before 1st pos `{br['flaring_before_first_pos']:,}`, "
        f"between 1st & last pos `{br['flaring_between_first_last_pos']:,}`, after last pos `{br['flaring_after_last_pos']:,}`."
    )
    lines.append("")
    lines.append("| Model | Non-Flaring FPR | Flaring Pre-1st FPR | Flaring Between FPR | Flaring Post-Last FPR | HARP Max ROC AUC | Flaring ≥1 / ≥10% (29) | Non-Flaring ≥1 / ≥10% (580) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        f_m = fal[m]
        h_m = hl[m]
        auc_s = f"{h_m['max_score_roc_auc']:.3f}" + ("*" if h_m["is_hard_label_baseline"] else "")
        lines.append(
            f"| `{m}` | {f3(f_m['non_flaring_harps']['fpr'])} | {f3(f_m['flaring_before_first_pos']['fpr'])} | "
            f"{f3(f_m['flaring_between_first_last_pos']['fpr'])} | {f3(f_m['flaring_after_last_pos']['fpr'])} | "
            f"{auc_s} | {h_m['flaring_any_above']} / {h_m['flaring_ge10pct']} | "
            f"{h_m['nonflaring_any_above']} / {h_m['nonflaring_ge10pct']} |"
        )
    lines.append("")

    # 2. Paired TSS differences
    lines.append("## 2. Additional Paired TSS Differences (2,000 HARP-Bootstrap Draws, Seed 0)")
    for pname, pdiff in d["paired_tss_differences"].items():
        ci = pdiff["ci95"]
        sig = "excludes 0" if pdiff["excludes_zero"] else "includes 0"
        lines.append(f"- `{pname}`: `{f3(pdiff['point_diff'])}` [95% CI: `{f3(ci[0])}`, `{f3(ci[1])}`] ({sig}; `{pdiff['n_skipped']}` skipped)")
    lines.append("")

    # 3. HARP-equal-weighted TSS & 4. Flare-event metrics combined or side-by-side compactly
    lines.append("## 3–4. HARP-Equal-Weighted TSS & 2015 Flare-Event Metrics")
    lines.append(
        f"- **2015 Flare Events:** `{ev_sum['observable_2015_events']}` observable `(flare, HARP)` events with `>=1` usable row in `[T-24h, T)` "
        f"(`{ev_sum['total_2015_matched_events']}` total matched in 2015; `{len(ev_sum['unobservable_zero_row_events'])}` had `0` usable rows in window)."
    )
    lines.append("")
    lines.append("| Model | Mean Flaring Rec | Mean Non-Flaring FPR | HARP-Eq TSS [95% CI] | Event Hits (120) | Hit Rate [95% CI] | Median Earliest Lead (h) |")
    lines.append("|---|---:|---:|---|---:|---|---:|")
    for m in models:
        eq = d["harp_equal_weighted_tss"][m]
        ev = ev_m[m]
        eq_ci = eq["ci95"]
        ev_ci = ev["ci95"]
        lines.append(
            f"| `{m}` | {f3(eq['mean_flaring_recall'])} | {f3(eq['mean_nonflaring_fpr'])} | "
            f"{f3(eq['harp_equal_tss'])} [{f3(eq_ci[0])}, {f3(eq_ci[1])}] | "
            f"{ev['hits']}/{ev['n_observable_events']} | {f3(ev['hit_rate'])} [{f3(ev_ci[0])}, {f3(ev_ci[1])}] | "
            f"{f3(ev['median_earliest_lead_hours'])} |"
        )
    lines.append("")

    # 5–6. Figures & Calibration/Baseline Notes
    lines.append("## 5–6. Figures & Methodological Notes")
    lines.append(f"- **Figures:** `{figs['harp_timelines']}`, `{figs['roc_curves']}`, `{figs['pr_curves']}`.")
    lines.append("- **Calibration & Brier Score:** Brier score is intentionally omitted; class-weighted models (`scale_pos_weight`, balanced RF, `class_weight='balanced'`) produce uncalibrated scores whose Brier values are not comparable to hard-label (`0`/`1`) baselines.")
    lines.append("- **Hard-Label ROC AUC (`*`):** ROC AUC on binary hard-label baselines (`persistence`, `usflux_median`) is not meaningful because only one non-trivial operating point exists.")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_md_path} ({len(lines)} lines) from {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default="stage4_analyze.log")
    args = p.parse_args()
    generate_stage4_report(args.results, args.out, args.log_name)


if __name__ == "__main__":
    main()
