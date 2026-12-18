import argparse
import json


def f3(v):
    return "N/A" if v is None else f"{v:.3f}"


def generate_stage5_report(json_path: str, out_md_path: str, log_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    sp = d["splits_ar_breakdown"]
    fprs = d["fpr_by_ar_status"]
    ev = d["ar_only_evaluation"]
    pdiffs = d["paired_tss_diffs_ar_only"]
    hm = d["harp_level_max_score_roc_auc_ar_only"]
    wh = d["within_harp_auc_all_neg_ar_only"]
    models = list(ev.keys())

    lines = []
    lines.append("# Stage 5 Report — AR-Restricted Protocol B Evaluation (`has_ar == True`)")
    lines.append("")
    lines.append(f"**Input:** `stage5_results.json` (log: `{log_name}`; `2,000` HARP-bootstrap draws, `seed=0`, stored thresholds unchanged)")
    lines.append("")
    lines.append("## 1. Train & Test Breakdown by `has_ar`")
    lines.append("| Split | Subset | HARPs (Flaring / Non-Flaring) | Rows | Positives | Negatives |")
    lines.append("|---|---|---|---:|---:|---:|")
    for sname, skey in [("Train B", "train"), ("Test B", "test")]:
        for lbl, lkey in [("`has_ar=True`", "with_ar"), ("`has_ar=False`", "without_ar")]:
            x = sp[skey][lkey]
            lines.append(
                f"| {sname} | {lbl} | {x['harps']} ({x['flaring_harps']} / {x['nonflaring_harps']}) | "
                f"{x['rows']:,} | {x['positive_rows']:,} | {x['negative_rows']:,} |"
            )
    lines.append("")

    first_ev = ev[models[0]]
    lines.append(
        f"## 2–3. Test FPR by AR Status & Re-Evaluation on `has_ar=True` "
        f"(`{first_ev['n_rows']:,}` rows, `{first_ev['n_pos']:,}` pos, prev `{first_ev['prevalence']*100:.3f}%`, "
        f"`{first_ev['n_flaring_harps']}` fl / `{first_ev['n_nonflaring_harps']}` non-fl; `{first_ev['n_skipped_boot']}` boot skipped)"
    )
    lines.append("| Model (Thr) | FPR (`noAR` / `AR` [95% CI]) | AR-Only TSS [95% CI] | ΔTSS vs Full [95% CI] | Recall [95% CI] | Prec [95% CI] | HARP Max AUC (`AR`) |")
    lines.append("|---|---:|---|---|---|---:|---:|")
    for m in models:
        e = ev[m]
        fp = fprs[m]
        thr_s = f"{e['threshold']:.2f}" if e["threshold"] is not None else "hard"
        ci_t = e["tss_ci95"]
        ci_d = e["tss_ar_minus_full_ci95"]
        ci_r = e["recall_ci95"]
        ci_f = e["fpr_ci95"]
        ci_p = e["precision_ci95"]
        auc_s = f"{hm[m]['roc_auc_ar_only']:.3f}" + ("*" if hm[m]["is_hard_label_baseline"] else "")
        lines.append(
            f"| `{m}` ({thr_s}) | {f3(fp['without_ar_fpr'])} / {f3(e['fpr'])} [{f3(ci_f[0])}, {f3(ci_f[1])}] | "
            f"{f3(e['tss'])} [{f3(ci_t[0])}, {f3(ci_t[1])}] | "
            f"{e['tss_ar_minus_full']:+.3f} [{ci_d[0]:+.3f}, {ci_d[1]:+.3f}] | "
            f"{f3(e['recall'])} [{f3(ci_r[0])}, {f3(ci_r[1])}] | {f3(e['precision'])} [{f3(ci_p[0])}, {f3(ci_p[1])}] | {auc_s} |"
        )
    lines.append("")

    lines.append("## 3b. Paired TSS Differences (`has_ar=True` vs. Full Test Set; `0` Skipped)")
    lines.append("| Comparison | AR-Only Diff [95% CI] | Full Diff | Δ(AR - Full) [95% Coupled CI] |")
    lines.append("|---|---|---|---|")
    for pname, pv in pdiffs.items():
        ca = pv["ar_only_ci95"]
        cd = pv["ar_diff_minus_full_diff_ci95"]
        lines.append(
            f"| `{pname}` | {pv['ar_only_diff']:+.3f} [{ca[0]:+.3f}, {ca[1]:+.3f}] | {pv['full_set_diff']:+.3f} | "
            f"{pv['ar_diff_minus_full_diff']:+.3f} [{cd[0]:+.3f}, {cd[1]:+.3f}] |"
        )
    lines.append("")

    n_wh = next(iter(wh.values()))["n_eligible_harps"]
    lines.append(f"## 4. Within-HARP All-Negatives AUC (`has_ar=True`, {n_wh}/{sp['test']['with_ar']['flaring_harps']} Flaring HARPs)")
    lines.append("| Model | Mean AUC [95% HARP CI] | Median AUC | HARPs > 0.7 |")
    lines.append("|---|---|---:|---:|")
    for m, wv in wh.items():
        cw = wv["ci95"]
        lines.append(
            f"| `{m}` | {f3(wv['mean'])} [{f3(cw[0])}, {f3(cw[1])}] | {f3(wv['median'])} | {wv['count_gt_0_7']}/{n_wh} ({f3(wv['share_gt_0_7'])}) |"
        )
    lines.append("")
    lines.append("*Note: `*` marks hard-label baselines whose HARP-level ROC AUC is not meaningful. All 29 flaring Test B HARPs have `has_ar=True`.*")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_md_path} ({len(lines)} lines) from {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default="stage5_analyze.log")
    args = p.parse_args()
    generate_stage5_report(args.results, args.out, args.log_name)


if __name__ == "__main__":
    main()
