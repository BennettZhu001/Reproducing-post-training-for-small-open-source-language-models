#!/usr/bin/env python3
"""The stage-to-stage forgetting matrix and the continual-learning metrics (Paper 1 protocol).

    python analysis/forgetting_matrix.py --pipelines S_A S_B --multitask MT

R[i][j] = score on domain j after stage i (row 0 = the SFT start). Domains are the eval-suite
domains (math, code, if, knowledge); `knowledge` (MMLU-Pro) is never trained, so its column is pure
forgetting. With a training order d_1..d_T:

    ACC   final average over trained domains            mean_j R[T][d_j]
    BWT   backward transfer (negative = forgetting)     mean_{j<T} R[T][d_j] - R[j][d_j]
    FWT   forward transfer                              mean_{j>1} R[j-1][d_j] - R[0][d_j]
    F_j   forgetting of domain d_j                      max_{j<=i<T} R[i][d_j] - R[T][d_j]
    MT ratio  ACC(continual) / ACC(multitask)           below 1 = the price of training one domain at a time

Standard errors: each cell carries its eval SE; derived metrics add variances assuming independence,
which over-states their SE (cells share problems, so paired errors would be smaller). Seed variance
is not in these SEs: compare against the A0 seed spread before reading small BWT values.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import yaml

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def domain_cells(summary_path: str, domains: dict) -> dict[str, tuple[float, float]]:
    """{domain: (score, se)} from a run_eval summary.json; a domain's SE averages its benchmarks'."""
    s = json.load(open(summary_path))
    out = {}
    for d, benches in domains.items():
        if all(b in s["benchmarks"] for b in benches):
            m = sum(s["benchmarks"][b]["mean"] for b in benches) / len(benches)
            se = math.sqrt(sum(s["benchmarks"][b]["se"] ** 2 for b in benches)) / len(benches)
            out[d] = (m, se)
    return out


def metrics(R: list[dict], order: list[str]) -> dict:
    """R: list of {domain: (score, se)} rows, R[0] = start, R[i] = after stage i. order: trained domains."""
    T = len(order)
    assert len(R) == T + 1, "need one row per stage plus the start row"

    def v(i, d):
        return R[i][d][0]

    def var(i, d):
        return R[i][d][1] ** 2

    acc = sum(v(T, d) for d in order) / T
    acc_se = math.sqrt(sum(var(T, d) for d in order)) / T
    out = {"ACC": (acc, acc_se)}
    if T > 1:
        bwt_terms = [(v(T, d) - v(j + 1, d), var(T, d) + var(j + 1, d)) for j, d in enumerate(order[:-1])]
        out["BWT"] = (sum(t for t, _ in bwt_terms) / (T - 1), math.sqrt(sum(s for _, s in bwt_terms)) / (T - 1))
        fwt_terms = [(v(j, d) - v(0, d), var(j, d) + var(0, d)) for j, d in enumerate(order) if j >= 1]
        out["FWT"] = (sum(t for t, _ in fwt_terms) / (T - 1), math.sqrt(sum(s for _, s in fwt_terms)) / (T - 1))
        out["forgetting"] = {d: max(v(i, d) for i in range(j + 1, T + 1)) - v(T, d) for j, d in enumerate(order[:-1])}
    for d in R[0]:
        if d not in order:  # untrained domains: net drift from the start
            out[f"drift_{d}"] = (v(T, d) - v(0, d), math.sqrt(var(T, d) + var(0, d)))
    return out


def render(R, row_names, domains, order) -> str:
    head = "| after | " + " | ".join(domains) + " |\n|---|" + "---|" * len(domains) + "\n"
    rows = []
    for name, r in zip(row_names, R):
        cells = [f"{r[d][0] * 100:.1f} ± {r[d][1] * 100:.1f}" if d in r else "–" for d in domains]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", nargs="+", default=["S_A", "S_B"])
    ap.add_argument("--multitask", default="MT")
    ap.add_argument("--suite", default="full")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs_root = os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs"))
    models = os.path.expanduser(os.environ.get("T4_MODELS", "~/t4/models"))
    spec = yaml.safe_load(open(os.path.join(BUILD, "configs", "runs.yaml")))
    domains = yaml.safe_load(open(os.path.join(BUILD, "eval", "suites.yaml")))["domains"]
    start = domain_cells(os.path.join(models, "qwen3-4b-sft", "eval", a.suite, "summary.json"), domains)
    report = ["# Forgetting matrix\n"]
    accs = {}
    for pname in a.pipelines:
        p = spec["pipelines"][pname]
        R, names = [start], ["SFT (start)"]
        for rid in p["stages"]:
            R.append(domain_cells(os.path.join(runs_root, rid, "export", "final", "eval", a.suite, "summary.json"), domains))
            names.append(rid)
        m = metrics(R, p["order"])
        accs[pname] = m["ACC"][0]
        report.append(f"## {pname}: {' -> '.join(p['order'])}\n")
        report.append(render(R, names, list(domains), p["order"]) + "\n")
        report.append("\n".join(f"- **{k}**: {v[0] * 100:+.1f} ± {v[1] * 100:.1f}" if isinstance(v, tuple) else f"- **{k}**: " + ", ".join(f"{d} {x * 100:.1f}" for d, x in v.items()) for k, v in m.items()) + "\n")
    mt_path = os.path.join(runs_root, a.multitask, "export", "final", "eval", a.suite, "summary.json")
    if os.path.exists(mt_path):
        mt = domain_cells(mt_path, domains)
        trained = spec["pipelines"][a.pipelines[0]]["order"]
        mt_acc = sum(mt[d][0] for d in trained) / len(trained)
        report.append(f"## Multitask control\n\nACC(MT) = {mt_acc * 100:.1f}. Continual-to-multitask ratio: " + ", ".join(f"{k} {v / mt_acc:.3f}" for k, v in accs.items()) + "\n")
    text = "\n".join(report)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
