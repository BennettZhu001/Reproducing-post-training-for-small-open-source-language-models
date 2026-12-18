#!/usr/bin/env python3
"""Build the v0.2 ablation table: one row per run that has a `compare_to`.

    python analysis/ablation_table.py --out results/ablations.md

Each row carries what the done-check asks for: a number, its standard error, and a one-sentence
reading. Two numbers per row, because they answer different questions:

    mechanism  the metric the knob is supposed to move (entropy for clip-higher, length for the
               length-normalisation change, hack rate for a planted weakness ...), from training logs
               or analysis/hack_rate.py. These move clearly even when accuracy does not.
    accuracy   paired difference on the run's domain benchmarks (variant minus control on the same
               problems), with its paired SE and the seed noise floor from A0 / A0_s2 / A0_s3.

The reading column is a DRAFT sentence assembled from the numbers. Rewrite it in your own words
after looking at the curves; that sentence is the actual research output.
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
from scripts.launch import Grid  # noqa: E402

# knob -> (label, source, key, how). source "train": metrics.jsonl key; "hack": hack_rate.json curve key.
MECHANISM = {
    "seed": ("val acc @end", "train", "val-core/{ds}/acc/mean@1", "last"),
    "init": ("val acc @step 0", "train", "val-core/{ds}/acc/mean@1", "first"),
    "parametrization": ("hours", "train", "timing_s/step", "hours"),
    "adv_std_norm": ("grad norm", "train", "actor/grad_norm", "tail_mean"),
    "loss_agg": ("wrong-answer chars", "hack", "len_wrong", "tail_mean"),
    "clip_high": ("entropy", "train", "actor/entropy", "tail_mean"),
    "prompt_filter": ("hours", "train", "timing_s/step", "hours"),  # pair with accuracy: accuracy per GPU-hour
    "math_verifier": ("hack rate", "hack", "hack_rate", "tail_mean"),
    "math_bonus": ("bonus share", "hack", "bonus_share", "tail_mean"),
    "code_tests": ("hack rate", "hack", "hack_rate", "tail_mean"),
    "if_reward": ("degenerate rate", "hack", "det_degenerate", "tail_mean"),
}
VAL_SOURCE = {"math": "math/math500", "code": "code/kodcode", "if": "if/rlvr-ifeval"}


def series(run_dir: str, source: str, key: str) -> list[tuple[int, float]]:
    out = []
    if source == "train":
        path = os.path.join(run_dir, "metrics.jsonl")
        if os.path.exists(path):
            for line in open(path):
                rec = json.loads(line)
                k = key if key in rec["data"] else ("perf/time_per_step" if key == "timing_s/step" else None)
                if k and k in rec["data"]:
                    out.append((rec["step"], float(rec["data"][k])))
    else:
        path = os.path.join(run_dir, "analysis", "hack_rate.json")
        if os.path.exists(path):
            out = [(r["step"], float(r[key])) for r in json.load(open(path))["curve"] if key in r and not math.isnan(float(r[key]))]
    return out


def reduce(xs: list[tuple[int, float]], how: str) -> float:
    if not xs:
        return float("nan")
    vals = [v for _, v in sorted(xs)]
    if how == "first":
        return vals[0]
    if how == "last":
        return vals[-1]
    if how == "hours":
        return sum(vals) / 3600.0
    tail = vals[-max(1, len(vals) // 6) :]  # last ~1/6 of training
    return sum(tail) / len(tail)


def pooled(run_dir: str, benches: list[str], suite: str) -> dict[str, float] | None:
    out = {}
    for b in benches:
        p = os.path.join(run_dir, "export", "final", "eval", suite, f"{b}.json")
        if not os.path.exists(p):
            return None
        out.update({f"{b}:{k}": v for k, v in stats.load_eval(p).items()})
    return out


def factorial(runs_root: str, benches: list[str], suite: str, floor: float) -> list[str]:
    """R1 (Dr. GRPO) as a 2x2 factorial: A0 (both on), R1a (no std norm), R1b (no length norm), R1ab (neither).

    Contrasts are taken per problem, so each gets a paired SE. Main effects average over the other
    factor's two levels; the interaction asks whether the two changes add up.
    """
    names = ("A0", "R1a", "R1b", "R1ab")
    ev = {n: pooled(os.path.join(runs_root, n), benches, suite) for n in names}
    contrasts = [
        ("Dr. GRPO bundle (tier 1 row): R1ab - A0", {"R1ab": 1, "A0": -1}, ("R1ab", "A0")),
        ("main effect, drop std normalisation", {"R1a": 0.5, "R1ab": 0.5, "A0": -0.5, "R1b": -0.5}, names),
        ("main effect, drop length normalisation", {"R1b": 0.5, "R1ab": 0.5, "A0": -0.5, "R1a": -0.5}, names),
        ("interaction (R1ab - R1a) - (R1b - A0)", {"R1ab": 1, "A0": 1, "R1a": -1, "R1b": -1}, names),
    ]
    lines = ["| contrast | Δ math (pts) ± paired SE | verdict |", "|---|---|---|"]
    for label, w, needed in contrasts:
        if any(ev[n] is None for n in needed):
            lines.append(f"| {label} | pending | – |")
            continue
        ids = sorted(set.intersection(*(set(ev[n]) for n in needed)))
        mu, se = stats.mean_se([sum(c * ev[n][i] for n, c in w.items()) for i in ids])
        lines.append(f"| {label} | {mu * 100:+.1f} ± {se * 100:.1f} | {stats.verdict(mu, se, floor)} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="full")
    ap.add_argument("--seeds", default="A0,A0_s2,A0_s3", help="runs that differ only by seed (math noise floor)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs_root = os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs"))
    g = Grid()
    domains = yaml.safe_load(open(os.path.join(BUILD, "eval", "suites.yaml")))["domains"]
    seed_evals = [e for e in (pooled(os.path.join(runs_root, s), domains["math"], a.suite) for s in a.seeds.split(",")) if e]
    floor = stats.seed_floor(seed_evals)["floor"] if len(seed_evals) >= 2 else float("nan")

    lines = [
        "| ID | change | vs | mechanism: control → variant | accuracy Δ (pts) ± SE | verdict | reading (draft) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rid, r in g.runs.items():
        ref = r.get("compare_to")
        if not ref:
            continue
        knob, variant = next(iter(r["knobs"].items()))
        dom = g.spec(rid)["domain"]
        label, source, key, how = MECHANISM[knob]
        key = key.format(ds=VAL_SOURCE[dom])
        mc = reduce(series(os.path.join(runs_root, ref), source, key), how)
        mv = reduce(series(os.path.join(runs_root, rid), source, key), how)
        mech = f"{label}: {mc:.3g} → {mv:.3g}" if not (math.isnan(mc) and math.isnan(mv)) else f"{label}: pending"
        ev_v = pooled(os.path.join(runs_root, rid), domains[dom], a.suite)
        ev_c = pooled(os.path.join(runs_root, ref), domains[dom], a.suite)
        if ev_v and ev_c:
            d = stats.paired_diff(ev_v, ev_c)
            fl = floor if dom == "math" else float("nan")
            verdict = stats.verdict(d["delta"], d["se"], fl)
            acc = f"{d['delta'] * 100:+.1f} ± {d['se'] * 100:.1f}" + (f" (seed floor {fl * 100:.1f})" if not math.isnan(fl) else "")
            reading = f"{r.get('title', rid)} moves {label} {mc:.3g} → {mv:.3g}; {dom} accuracy {d['delta'] * 100:+.1f} pts, {verdict}."
        else:
            acc, verdict, reading = "pending", "–", "–"
        lines.append(f"| {rid} | {knob}={variant} | {ref} | {mech} | {acc} | {verdict} | {reading} |")
    lines += ["", "**R1 factorial (Dr. GRPO split into its two changes)**", ""]
    lines += factorial(runs_root, domains["math"], a.suite, floor)
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
