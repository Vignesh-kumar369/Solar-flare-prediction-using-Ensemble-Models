import argparse
import json


def f3(v):
    return f"{v:.3f}"


def generate_stage4c_report(json_path: str, out_md_path: str, log_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    ff = d["first_flare_clean"]
    dp = ff["dropped_predictor"]

    lines = []
    lines.append("# Stage 4c Report — Paired Within-HARP AUC Differences & Clean First-Flare Table")
    lines.append("")
    lines.append(f"**Input:** `stage4c_results.json` (log: `{log_name}`; `{d['n_boot']:,}` HARP-bootstrap draws, `seed={d['seed']}`)")
    lines.append("")
    lines.append(f"## 1. All-Negatives Within-HARP Paired AUC Differences ({d['all_negatives_n_harps']} Eligible HARPs)")
    lines.append("| Comparison | Mean Diff | 95% HARP-Boot CI | Excludes 0 | HARP Wins |")
    lines.append("|---|---:|---|---:|---:|")
    for pname, pv in d["paired_auc_diffs"].items():
        ci = pv["ci95"]
        lines.append(
            f"| `{pname}` | {pv['point_mean_diff']:+.3f} | [{f3(ci[0])}, {f3(ci[1])}] | {pv['excludes_zero']} | {pv['n_wins']}/{pv['n_harps']} |"
        )
    lines.append("")
    lines.append(f"## 2. First-Flare Setting ({ff['n_eligible_harps']} HARPs; `{dp['name']}` Dropped)")
    lines.append(f"- *Excluded predictor (`{dp['name']}`):* {dp['reason']}")
    lines.append("")
    lines.append("| Predictor | Mean AUC [95% HARP CI] | Median AUC | HARPs AUC > 0.7 |")
    lines.append("|---|---|---:|---:|")
    n_el = ff["n_eligible_harps"]
    for p, s in ff["summary"].items():
        ci = s["mean_boot_ci95"]
        lines.append(
            f"| `{p}` | {f3(s['mean'])} [{f3(ci[0])}, {f3(ci[1])}] | {f3(s['median'])} | {s['count_gt_0_7']}/{n_el} ({f3(s['share_gt_0_7'])}) |"
        )

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_md_path} ({len(lines)} lines) from {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-name", default="stage4c_analyze.log")
    args = p.parse_args()
    generate_stage4c_report(args.results, args.out, args.log_name)


if __name__ == "__main__":
    main()
