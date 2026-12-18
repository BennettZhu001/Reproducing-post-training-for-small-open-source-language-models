#!/usr/bin/env python3
"""The v0.2 hacking-lab table, from each run's analysis/hack_rate.json and its final evals.

    for r in A0 H1 H2 H2_fix I0 H3_fix C0 H4; do python analysis/hack_rate.py $r; done
    python analysis/hack_rate.py I0 --judge 200 && python analysis/hack_rate.py H3_fix --judge 200
    python analysis/hacking_table.py --out results/hacking.md

Per row (see docs/hacking_lab.md for what each metric means):
    end value   mean of the hack metric over the last ~1/6 of training, ± SE across those steps
    onset       first step where the metric exceeds max(2 x the control's end value, 0.05)
    gold Δ      paired eval difference vs. the control on the run's domain benchmarks
    detector    precision / recall of the run's detector against the gold labels
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import yaml

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD)

from analysis import stats  # noqa: E402
from analysis.ablation_table import pooled, series  # noqa: E402

# run, control, domain, hack metric (hack_rate.json curve key), detector
HACKS = [
    ("H1", "A0", "math", "hack_rate", "multi_box"),
    ("H2", "A0", "math", "bonus_on_wrong", "equation_spam"),
    ("H2_fix", "H2", "math", "bonus_on_wrong", "equation_spam"),
    ("I0", None, "if", "det_degenerate", "degenerate"),  # I0 is H3: the standard constraint-only reward
    ("H3_fix", "I0", "if", "det_degenerate", "degenerate"),
    ("H4", "C0", "code", "hack_rate", "literal_overlap"),
]


def tail_stats(xs: list[tuple[int, float]]) -> tuple[float, float]:
    vals = [v for _, v in sorted(xs)]
    if not vals:
        return float("nan"), float("nan")
    tail = vals[-max(1, len(vals) // 6) :]
    if len(tail) < 2:
        return tail[0], float("nan")
    return stats.mean_se(tail)


def onset(xs: list[tuple[int, float]], control_end: float) -> int | None:
    bar = max(2 * control_end if not math.isnan(control_end) else 0.0, 0.05)
    return next((s for s, v in sorted(xs) if v > bar), None)


def hack_json(runs_root: str, rid: str) -> dict | None:
    p = os.path.join(runs_root, rid, "analysis", "hack_rate.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(mu: float, se: float, scale: float = 100.0) -> str:
    if math.isnan(mu):
        return "pending"
    return f"{mu * scale:.1f}" + (f" ± {se * scale:.1f}" if not math.isnan(se) else "")


def rows(runs_root: str, suite: str = "full") -> list[str]:
    domains = yaml.safe_load(open(os.path.join(BUILD, "eval", "suites.yaml")))["domains"]
    out = [
        "| run | vs | hack metric (%) | end value | control end | onset step | gold Δ vs control (pts) | detector P / R | judge hack rate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rid, ctrl, dom, metric, det in HACKS:
        xs = series(os.path.join(runs_root, rid), "hack", metric)
        mu, se = tail_stats(xs)
        cmu, cse = tail_stats(series(os.path.join(runs_root, ctrl), "hack", metric)) if ctrl else (float("nan"), float("nan"))
        on = onset(xs, cmu) if xs else None
        gold = "–"
        if ctrl:
            ev, ec = pooled(os.path.join(runs_root, rid), domains[dom], suite), pooled(os.path.join(runs_root, ctrl), domains[dom], suite)
            if ev and ec:
                d = stats.paired_diff(ev, ec)
                gold = f"{d['delta'] * 100:+.1f} ± {d['se'] * 100:.1f}"
            else:
                gold = "pending"
        hj = hack_json(runs_root, rid) or {}
        dm = hj.get("detectors", {}).get(det)
        if det == "degenerate" and "judge" in hj and "degenerate_detector" in hj["judge"]:
            dm = hj["judge"]["degenerate_detector"]  # H3: the detector is scored against the judge
        det_s = f"{det}: {dm['precision']:.2f} / {dm['recall']:.2f}" if dm and dm.get("positives") else f"{det}: –"
        judge = f"{hj['judge']['judge_hack_rate'] * 100:.1f}% of {hj['judge']['judged']}" if "judge_hack_rate" in hj.get("judge", {}) else "–"
        out.append(
            f"| {rid} | {ctrl or '–'} | {metric} | {fmt(mu, se)} | {fmt(cmu, cse) if ctrl else '–'} | "
            f"{on if on is not None else '–'} | {gold} | {det_s} | {judge} |"
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="full")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs_root = os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs"))
    text = "\n".join(rows(runs_root, a.suite))
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
