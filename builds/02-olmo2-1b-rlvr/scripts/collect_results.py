#!/usr/bin/env python3
"""Turn OLMES output directories into tables, paired comparisons and learning curves.

Every directory written by scripts/eval_ckpt.sh holds meta.json (who/what/which step),
metrics-all.jsonl (task scores) and task-NNN-<task>-predictions.jsonl (per-question
scores). This script only reads those files, so it runs anywhere (no GPU, no OLMES).

    python scripts/collect_results.py table   [--root eval_out] [--csv results/results.csv]
    python scripts/collect_results.py check   eval_out/official/DPO/main/full --target "OLMo 2 1B DPO"
    python scripts/collect_results.py compare eval_out/e3_stage1/step_400/quick eval_out/official/RLVR1/step_400/quick
    python scripts/collect_results.py plot    --labels official-RLVR1 e3_stage1 --suite quick --out reports/stage1_curve.png

Metric choices (calibrated by run E0, see README):
    gsm8k    exact_match                     (OLMES gsm8k::tulu primary metric)
    math     exact_match_flex, macro over the 7 MATH subjects  (Tulu 3 reports "Flex")
    math_em  exact_match, macro              (OLMES minerva_math::tulu primary metric)
    math500  exact_match_flex on MATH-500    (quick suite)
    ifeval   prompt_level_loose_acc          (Tulu 3 / model card)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

BUILD_DIR = Path(__file__).resolve().parents[1]
MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
REGRESSION_KEYS = {  # alias in metrics-all.jsonl -> column name
    "mmlu:mc::tulu": "mmlu", "bbh:cot-v1::tulu": "bbh", "drop::llama3": "drop",
    "popqa::tulu": "popqa", "truthfulqa::tulu": "truthfulqa",
}
N_QUESTIONS = {"gsm8k": 1319, "math": 5000, "math500": 500, "ifeval": 541}  # for the ±1 SE band
COLUMNS = ["gsm8k", "math", "math_em", "math500", "ifeval", "ifeval_strict", *REGRESSION_KEYS.values()]


# ---------------------------------------------------------------------------
# Reading one eval directory
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def task_key(entry: dict[str, Any]) -> str:
    """OLMES task_name without the ::regime suffix, e.g. 'minerva_math_algebra'."""
    return entry.get("task_name", "").split("::")[0]


def alias(entry: dict[str, Any]) -> str:
    return (entry.get("task_config") or {}).get("metadata", {}).get("alias") or entry.get("task_name", "")


def scores(eval_dir: Path) -> dict[str, float]:
    """Headline numbers (in %) for one eval directory."""
    entries = read_jsonl(eval_dir / "metrics-all.jsonl")
    by_task = {task_key(e): e for e in entries}
    out: dict[str, float] = {}
    if "gsm8k" in by_task:
        out["gsm8k"] = 100 * by_task["gsm8k"]["metrics"]["exact_match"]
    subj = [by_task.get(f"minerva_math_{s}") for s in MATH_SUBJECTS]
    if all(subj):
        out["math"] = 100 * sum(e["metrics"]["exact_match_flex"] for e in subj) / len(subj)
        out["math_em"] = 100 * sum(e["metrics"]["exact_match"] for e in subj) / len(subj)
    if "minerva_math_500" in by_task:
        out["math500"] = 100 * by_task["minerva_math_500"]["metrics"]["exact_match_flex"]
    if "ifeval" in by_task:
        m = by_task["ifeval"]["metrics"]
        out["ifeval"] = 100 * m["prompt_level_loose_acc"]
        out["ifeval_strict"] = 100 * m.get("prompt_level_strict_acc", float("nan"))
    for e in entries:
        if alias(e) in REGRESSION_KEYS and "primary_score" in e.get("metrics", {}):
            out[REGRESSION_KEYS[alias(e)]] = 100 * e["metrics"]["primary_score"]
    return out


def per_question(eval_dir: Path, task: str, metric: str) -> dict[Any, float]:
    """{doc_id: score} for one task, read from its predictions file."""
    for e in read_jsonl(eval_dir / "metrics-all.jsonl"):
        if task_key(e) == task and "task_idx" in e:
            pattern = f"task-{int(e['task_idx']):03d}-*-predictions.jsonl"
            files = sorted(eval_dir.glob(pattern))
            if files:
                return {r["doc_id"]: float(r["metrics"][metric]) for r in read_jsonl(files[0])}
    raise FileNotFoundError(f"no predictions for {task} in {eval_dir}")


def load_runs(root: Path) -> list[dict[str, Any]]:
    rows = []
    for meta_path in sorted(root.rglob("meta.json")):
        d = meta_path.parent
        if not (d / "metrics-all.jsonl").exists():
            continue
        meta = json.loads(meta_path.read_text())
        rows.append({"dir": str(d), **{k: meta.get(k) for k in ("label", "step", "revision", "suite")}, **scores(d)})
    return rows


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------
def paired_diff(a: dict[Any, float], b: dict[Any, float], groups: dict[Any, str] | None = None):
    """Mean of (a - b) over shared questions and its standard error.

    Both models answered the same questions, so the paired SE is much smaller than the
    unpaired sqrt(p(1-p)/n) of each score: questions both get right or both get wrong do
    not add variance. With `groups` (e.g. MATH subject per question) the statistic is the
    macro average over groups, with Var = sum_g Var_g / (G^2 n_g).
    """
    shared = sorted(set(a) & set(b), key=str)
    if not shared:
        raise ValueError("no shared questions")
    buckets: dict[str, list[float]] = defaultdict(list)
    for q in shared:
        buckets[groups[q] if groups else "all"].append(a[q] - b[q])
    G = len(buckets)
    mean = sum(sum(v) / len(v) for v in buckets.values()) / G
    var = 0.0
    for v in buckets.values():
        n = len(v)
        mu = sum(v) / n
        s2 = sum((x - mu) ** 2 for x in v) / max(n - 1, 1)
        var += s2 / n / G**2
    return 100 * mean, 100 * math.sqrt(var), len(shared)


def compare(dir_a: Path, dir_b: Path) -> list[tuple[str, float, float, int]]:
    results = []
    for name, task, metric in [("gsm8k", "gsm8k", "exact_match"), ("math500", "minerva_math_500", "exact_match_flex"),
                               ("ifeval", "ifeval", "prompt_level_loose_acc")]:
        try:
            results.append((name, *paired_diff(per_question(dir_a, task, metric), per_question(dir_b, task, metric))))
        except (FileNotFoundError, ValueError, KeyError):
            pass
    try:  # full MATH: macro over subjects, questions keyed by (subject, doc_id)
        a, b, groups = {}, {}, {}
        for s in MATH_SUBJECTS:
            for src, dst in ((dir_a, a), (dir_b, b)):
                for q, v in per_question(src, f"minerva_math_{s}", "exact_match_flex").items():
                    dst[(s, q)] = v
                    groups[(s, q)] = s
        results.append(("math", *paired_diff(a, b, groups)))
    except (FileNotFoundError, ValueError, KeyError):
        pass
    return results


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def fmt(x: Any) -> str:
    return f"{x:.1f}" if isinstance(x, float) and not math.isnan(x) else ("" if x is None else str(x))


def cmd_table(args) -> None:
    rows = load_runs(args.root)
    rows.sort(key=lambda r: (r["label"] or "", r["suite"] or "", r["step"] if r["step"] is not None else 10**9))
    present = [c for c in COLUMNS if any(c in r for r in rows)]
    header = ["label", "step", "revision", "suite", *present]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c)) for c in header) + " |")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[*header, "dir"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


def cmd_check(args) -> int:
    """Compare one eval dir with a published row of results/targets.csv."""
    with open(args.targets) as f:
        targets = {r["model"]: r for r in csv.DictReader(f)}
    tol = targets.pop("tolerance")
    target = targets[args.target]
    got = scores(args.eval_dir)
    ok = True
    print(f"{'metric':<8} {'ours':>6} {'published':>9} {'diff':>6} {'tol':>5}")
    for m in ("gsm8k", "math", "math_em", "ifeval"):
        key = "math" if m == "math_em" else m
        if m not in got or not target.get(key):
            continue
        diff = got[m] - float(target[key])
        within = abs(diff) <= float(tol[key])
        if m != "math_em":
            ok &= within
        print(f"{m:<8} {got[m]:6.1f} {float(target[key]):9.1f} {diff:+6.1f} {float(tol[key]):5.1f}  {'ok' if within else 'OUT'}")
    print("math_em is shown only to decide which MATH metric matches the model card.")
    return 0 if ok else 1


def cmd_compare(args) -> None:
    print(f"A = {args.a}\nB = {args.b}\n")
    print(f"{'metric':<8} {'A - B':>7} {'paired SE':>9} {'95% CI':>17} {'n':>5}")
    for name, d, se, n in compare(args.a, args.b):
        lo, hi = d - 1.96 * se, d + 1.96 * se
        print(f"{name:<8} {d:+7.2f} {se:9.2f}   [{lo:+6.2f}, {hi:+6.2f}] {n:5d}")
    print("\nA gap is significant at ~95% when its CI excludes 0. This covers eval noise only;"
          "\nrun-to-run RL variance (seeds) adds on top, so treat |gap| < 2 SE as a match.")


def cmd_plot(args) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib not installed: `uv run --with matplotlib python scripts/collect_results.py plot ...`")
    # Validated categorical slots 1-3 (blue, orange, aqua) on a white surface; text in text inks.
    colors = ["#257de0", "#f47230", "#00b894"]
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    rows = [r for r in load_runs(args.root) if r["suite"] == args.suite and r["step"] is not None]
    metrics = [m for m in ("gsm8k", "math500" if args.suite == "quick" else "math", "ifeval")]
    titles = {"gsm8k": "GSM8K (8-shot, EM)", "math": "MATH (4-shot, flex EM)",
              "math500": "MATH-500 (4-shot, flex EM)", "ifeval": "IFEval (prompt loose)"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), dpi=150)
    for ax, m in zip(axes, metrics):
        for color, label in zip(colors, args.labels[:3]):
            pts = sorted((r["step"], r[m]) for r in rows if r["label"] == label and m in r)
            if not pts:
                continue
            xs, ys = zip(*pts)
            se = [100 * math.sqrt(max(y / 100 * (1 - y / 100), 1e-9) / N_QUESTIONS[m]) for y in ys]
            ax.fill_between(xs, [y - e for y, e in zip(ys, se)], [y + e for y, e in zip(ys, se)],
                            color=color, alpha=0.15, lw=0)
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, label=label)
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=ink)
        ax.set_title(titles[m], fontsize=10, color=ink, loc="left")
        ax.set_xlabel("RL training step", fontsize=9, color=ink2)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0].set_ylabel("score (%), band = ±1 binomial SE", fontsize=9, color=ink2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=ink)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--root", type=Path, default=BUILD_DIR / "eval_out")
    t.add_argument("--csv", type=Path)
    c = sub.add_parser("check")
    c.add_argument("eval_dir", type=Path)
    c.add_argument("--target", required=True, help='row name in results/targets.csv, e.g. "OLMo 2 1B DPO"')
    c.add_argument("--targets", type=Path, default=BUILD_DIR / "results" / "targets.csv")
    k = sub.add_parser("compare")
    k.add_argument("a", type=Path)
    k.add_argument("b", type=Path)
    q = sub.add_parser("plot")
    q.add_argument("--root", type=Path, default=BUILD_DIR / "eval_out")
    q.add_argument("--labels", nargs="+", required=True, help="up to 3 labels, official reference first")
    q.add_argument("--suite", default="quick")
    q.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "table":
        cmd_table(args)
    elif args.cmd == "check":
        return cmd_check(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    else:
        cmd_plot(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
