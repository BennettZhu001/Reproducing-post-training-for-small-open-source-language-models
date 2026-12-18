"""Compare context-management arms on the same evaluation items.

Input: FoldAgent `scripts/eval_bc.py` result files (results_YYYYMMDD_HHMMSS.json)
with a `results` list of {instance_id, data_source, score, status}.

Why paired statistics: every arm answers the same 150 questions, so the
question-to-question difficulty variance cancels in the difference. A paired
bootstrap over questions (and an exact McNemar test when scores are 0/1)
detects a 5-point gap that two independent standard errors would call noise.

Several seeds of one arm are averaged per question first, then bootstrapped
over questions, so seeds reduce within-question noise without being treated as
independent questions.

Usage:
  python -m ctxmgmt.analysis --arm E0="runs/e0/seed*/results_*.json" \
      --arm E2="runs/e2/seed*/results_*.json" --baseline E0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load_results(path: str | Path) -> dict[str, dict]:
    data = json.loads(Path(path).read_text())
    rows = data["results"] if isinstance(data, dict) else data
    out = {}
    for r in rows:
        iid = str(r.get("instance_id", r.get("query_id")))
        out[iid] = {"score": float(r.get("score") or 0.0), "source": r.get("data_source", "unknown")}
    return out


def average_seeds(runs: list[dict[str, dict]]) -> dict[str, dict]:
    """Per-question mean score over seeds; only questions present in every run are kept."""
    if not runs:
        return {}
    common = set(runs[0]).intersection(*runs[1:])
    return {
        q: {"score": mean(r[q]["score"] for r in runs), "source": runs[0][q]["source"], "n_seeds": len(runs)}
        for q in sorted(common)
    }


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = mean(xs)
    if n == 1:
        return m, float("nan")
    sd = pstdev(xs) * math.sqrt(n / (n - 1))
    return m, sd / math.sqrt(n)


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) and its 95% percentile CI, resampling questions."""
    if len(a) != len(b) or not a:
        raise ValueError("paired lists must be non-empty and equal length")
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def mcnemar_exact(a: list[float], b: list[float]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on 0/1 scores: counts (a right, b wrong), (a wrong, b right), p."""
    n01 = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    n10 = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    k, n = min(n01, n10), n01 + n10
    if n == 0:
        return n01, n10, 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return n01, n10, min(1.0, 2 * p)


def compare(arms: dict[str, dict[str, dict]], baseline: str, n_boot: int = 10000) -> str:
    """Markdown table: accuracy +- SE per arm, and paired difference vs the baseline."""
    common = set.intersection(*(set(v) for v in arms.values()))
    qs = sorted(common)
    base = [arms[baseline][q]["score"] for q in qs]
    binary = all(arms[a][q]["score"] in (0.0, 1.0) for a in arms for q in qs)
    lines = [f"{len(qs)} questions shared by all arms.", "",
             f"| arm | seeds | accuracy | SE | diff vs {baseline} | 95% CI | McNemar p |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for name, res in arms.items():
        xs = [res[q]["score"] for q in qs]
        m, se = mean_se(xs)
        seeds = next(iter(res.values())).get("n_seeds", 1) if res else 0
        if name == baseline:
            lines.append(f"| {name} | {seeds} | {100 * m:.1f} | {100 * se:.1f} | - | - | - |")
            continue
        d, lo, hi = paired_bootstrap(base, xs, n_boot=n_boot)
        p = f"{mcnemar_exact(base, xs)[2]:.3f}" if binary else "n/a"
        lines.append(f"| {name} | {seeds} | {100 * m:.1f} | {100 * se:.1f} | {100 * d:+.1f} "
                     f"| [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p} |")
    by_src: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for name, res in arms.items():
        for q in qs:
            by_src[res[q]["source"]][name].append(res[q]["score"])
    if len(by_src) > 1:
        lines += ["", "| subset | n | " + " | ".join(arms) + " |", "|---|---:|" + "---:|" * len(arms)]
        for src in sorted(by_src):
            n = len(next(iter(by_src[src].values())))
            cells = " | ".join(f"{100 * mean(by_src[src][a]):.1f}" for a in arms)
            lines.append(f"| {src} | {n} | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=GLOB")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    arms = {}
    for spec in args.arm:
        name, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            raise SystemExit(f"no files match {pattern!r} for arm {name}")
        arms[name] = average_seeds([load_results(f) for f in files])
    if args.baseline not in arms:
        raise SystemExit(f"baseline {args.baseline!r} is not one of the arms")
    print(compare(arms, args.baseline, n_boot=args.n_boot))


if __name__ == "__main__":
    main()
