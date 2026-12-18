"""Compare eval_math.py results with the reference paper and print a Markdown report.

Usage:
    python eval/summarize.py results/base.json results/step42.json [--judge results/step42.json]

Each column is one result file. The paper's GRPO and RL-ZVP rows come from eval/targets.json.
--judge names the file checked against the pass criteria (default: the last one).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parents[1]
ORDER = ["math500", "aime24", "aime25", "amc23", "minerva", "olympiadbench"]


def fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:.1f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--judge", type=Path, default=None)
    p.add_argument("--targets", type=Path, default=BUILD_DIR / "eval" / "targets.json")
    args = p.parse_args()

    targets = json.loads(args.targets.read_text())
    runs = [json.loads(r.read_text()) for r in args.results]
    n = runs[0]["settings"]["n"]
    acc, pas, best = f"acc@{n}", f"pass@{n}", f"best@{n}_verl"

    print(f"## Acc@{n} (mean over {n} samples, %), paper protocol\n")
    header = (
        ["benchmark", "paper GRPO", "paper RL-ZVP"]
        + [r["label"] for r in runs]
        + ["Δ last vs paper GRPO", "95% CI (last)"]
    )
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for b in ORDER:
        if not all(b in r["benchmarks"] for r in runs):
            continue
        ours = [r["benchmarks"][b][acc] for r in runs]
        paper = targets["grpo"][b]["acc"]
        lo, hi = runs[-1]["benchmarks"][b][f"{acc}_ci95"]
        row = [b, fmt(paper), fmt(targets["rl_zvp"][b]["acc"])] + [fmt(x) for x in ours]
        row += [f"{ours[-1] - paper:+.1f}", f"[{lo:.1f}, {hi:.1f}]"]
        print("| " + " | ".join(row) + " |")
    paper_avg = sum(targets["grpo"][b]["acc"] for b in ORDER) / len(ORDER)
    zvp_avg = sum(targets["rl_zvp"][b]["acc"] for b in ORDER) / len(ORDER)
    avgs = [r["average"][acc] for r in runs]
    print(
        "| **average** | "
        + " | ".join([fmt(paper_avg), fmt(zvp_avg)] + [fmt(a) for a in avgs])
        + f" | {avgs[-1] - paper_avg:+.1f} | |"
    )

    print(f"\n## Pass@{n} (%): unbiased estimator vs verl's bootstrap best@{n}\n")
    print("The paper's Pass@8 most likely comes from verl's validation logs, i.e. the best@n column.\n")
    header = (
        ["benchmark", "paper GRPO"] + [f"{r['label']} pass" for r in runs] + [f"{r['label']} best(verl)" for r in runs]
    )
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for b in ORDER:
        if not all(b in r["benchmarks"] for r in runs):
            continue
        row = [b, fmt(targets["grpo"][b]["pass"])]
        row += [fmt(r["benchmarks"][b][pas]) for r in runs] + [fmt(r["benchmarks"][b][best]) for r in runs]
        print("| " + " | ".join(row) + " |")

    print("\n## Diagnostics (last result)\n")
    cols = [
        "benchmark",
        "mean tokens",
        "truncated %",
        "has \\boxed %",
        "lighteval acc",
        "math_verify acc",
        "graders disagree %",
    ]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for b in ORDER:
        s = runs[-1]["benchmarks"].get(b)
        if s:
            print(
                f"| {b} | {s['mean_response_tokens']:.0f} | {s['truncated']:.1f} | {s['has_boxed']:.1f} | "
                f"{s['acc_lighteval']:.1f} | {s['acc_math_verify']:.1f} | {s['grader_disagree']:.1f} |"
            )

    judged = json.loads(args.judge.read_text()) if args.judge else runs[-1]
    crit = targets["pass_criteria"]
    bench = judged["benchmarks"]
    if not all(b in bench for b in ORDER):
        print(f"\n(pass criteria need all six benchmarks; `{judged['label']}` has {sorted(bench)})")
        return
    checks = [
        ("MATH500 Acc@8", bench["math500"][acc], crit["math500_acc_min"]),
        ("OlympiadBench Acc@8", bench["olympiadbench"][acc], crit["olympiadbench_acc_min"]),
        ("Minerva Acc@8", bench["minerva"][acc], crit["minerva_acc_min"]),
        ("6-benchmark average Acc@8", judged["average"][acc], crit["average6_acc_min"]),
    ]
    print(f"\n## Pass criteria for `{judged['label']}` (grader: {judged['settings']['grader']})\n")
    for name, value, minimum in checks:
        print(f"- {'PASS' if value >= minimum else 'MISS'}: {name} = {value:.1f} (need ≥ {minimum})")


if __name__ == "__main__":
    main()
