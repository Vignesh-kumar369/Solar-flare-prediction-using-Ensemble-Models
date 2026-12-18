import argparse
import json


def f3(v):
    return f"{v:.3f}"


def generate_stage4b_report(json_path: str, out_md_path: str, log_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    preds = d["predictors"]
    t1 = d["table1_all_neg_vs_pos"]
    t2 = d["table2_pre24h_neg_vs_pos"]

    lines = []
    lines.append("# Stage 4b Report — Within-HARP Timing Skill (Protocol B)")
    lines.append("")
    lines.append(f"**Input:** `stage4b_results.json` (log: `{log_name}`; `2,000` HARP-bootstrap draws, `seed=0`, `>=20` pos & `>=20` neg per eligible HARP)")
    lines.append("")

    for title, tab in [
        (f"## 1. All Negative vs. Positive Rows ({tab_n} Eligible HARPs)" if False else f"## 1. All Negative vs. Positive Rows ({t1['n_eligible_harps']} HARPs)", t1),
        (f"## 2. First-Flare Setting: >24 h Pre-1st-Pos Negative vs. Positive ({t2['n_eligible_harps']} HARPs)", t2),
    ]:
        lines.append(title)
        lines.append("| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs AUC > 0.7 |")
        lines.append("|---|---|---:|---:|")
        n_el = tab["n_eligible_harps"]
        for p in preds:
            s = tab["summary"][p]
            ci = s["mean_boot_ci95"]
            lines.append(
                f"| `{p}` | {f3(s['mean'])} [{f3(ci[0])}, {f3(ci[1])}] | {f3(s['median'])} | "
                f"{s['count_gt_0_7']}/{n_el} ({f3(s['share_gt_0_7'])}) |"
            )
        lines.append("")

    # Compact per-HARP table for the 29 eligible HARPs (Table 1)
    lines.append(f"### Per-HARP ROC AUC (Table 1, {t1['n_eligible_harps']} HARPs)")
    lines.append("| HARP (pos/neg) | `xgb` | `brf` | `logreg` | `xgb_no_lat` | `USFLUX` | `prior` | `hrs` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in t1["per_harp"]:
        a = r["aucs"]
        lines.append(
            f"| {r['HARPNUM']} ({r['n_pos']}/{r['n_neg']}) | {f3(a['xgboost'])} | {f3(a['brf'])} | "
            f"{f3(a['logreg_usflux_rvalue'])} | {f3(a['xgb_no_lat'])} | {f3(a['USFLUX'])} | "
            f"{f3(a['prior_mx_flares'])} | {f3(a['hours_since_first'])} |"
        )

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_md_path} ({len(lines)} lines) from {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default="stage4b_analyze.log")
    args = p.parse_args()
    generate_stage4b_report(args.results, args.out, args.log_name)


if __name__ == "__main__":
    main()
