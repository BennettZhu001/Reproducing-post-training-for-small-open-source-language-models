#!/usr/bin/env python3
"""GPU-hour budget and a two-queue schedule for the run grid.

    python analysis/budget.py                                  # default step-time guesses
    python analysis/budget.py --sec-per-step math=150,code=200 # after a pilot
    python analysis/budget.py --measured                       # medians of timing_s/step from finished runs
    python analysis/budget.py --tiers 1                        # the minimum set for the done-check

Step-time defaults are ESTIMATES for Qwen3-4B + LoRA on one RTX 5090 at 64 prompts x 8 samples.
Math, worked through: 512 rollouts x ~600 tokens (prompt + response) = ~3e5 tokens per step. The
update costs ~4 forward passes (old log-probs, forward, checkpoint recompute, activation backward;
LoRA skips the base weight gradients): 4 x 2 x 4e9 params x 3e5 tokens = ~1e16 FLOPs, ~2 min at
~85 TFLOPS (40% of a 5090's ~210 dense BF16). Generation adds ~45-60 s, set by the longest
response. So ~3 min. If responses average 1,000+ tokens, steps take ~2x longer (tier 1 then needs
~4 days instead of 2). Replace the defaults with measured values after the smoke test; every other
number here scales linearly with them.

The scheduler: tier-1 runs first, list-scheduled on two single-GPU queues (a run waits for the run
it continues from); then two-GPU runs once both queues are free; then the rest.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD)

from scripts.launch import Grid  # noqa: E402

DEFAULT_SPS = {"math": 180.0, "code": 210.0, "if": 120.0, "mix": 170.0}
# multipliers relative to a LoRA run of the same domain
FACTORS = {
    ("parametrization", "full"): 1.4,  # full FT on 2 GPUs: CPU optimizer step, bigger weight sync
    ("prompt_filter", "dynamic"): 1.5,  # DAPO oversampling: more generation per kept group
    ("if_reward", "judge"): 1.5,  # a judge call per rollout
}


def measured_sps(runs_root: str, grid: Grid) -> dict:
    by_dom: dict = {}
    for mfile in glob.glob(os.path.join(runs_root, "*", "metrics.jsonl")):
        rid = os.path.basename(os.path.dirname(mfile))
        if rid not in grid.runs or grid.spec(rid)["knobs"]:
            continue  # only plain LoRA runs calibrate the base step time
        vals = []
        for line in open(mfile):
            d = json.loads(line).get("data", {})
            if "timing_s/step" in d:
                vals.append(float(d["timing_s/step"]))
        if len(vals) > 5:
            by_dom.setdefault(grid.spec(rid)["domain"], []).append(statistics.median(vals[2:]))
    return {d: statistics.median(v) for d, v in by_dom.items()}


def run_hours(grid: Grid, rid: str, sps: dict) -> tuple[float, int]:
    s = grid.spec(rid)
    f = 1.0
    for kv in s["knobs"].items():
        f *= FACTORS.get(kv, 1.0)
    gpus = 2 if s["knobs"].get("parametrization") == "full" else 1
    return s["steps"] * sps[s["domain"]] * f / 3600.0, gpus


def schedule(grid: Grid, tiers: set, sps: dict):
    jobs = {rid: run_hours(grid, rid, sps) for rid in grid.runs if grid.spec(rid)["tier"] in tiers}
    dep = {rid: grid.spec(rid).get("init_from") for rid in jobs}
    for rid, d in dep.items():
        if d and d not in jobs:
            raise SystemExit(f"{rid} continues from {d}, which is not in the selected tiers")
    slots = [[0.0, []], [0.0, []]]
    end: dict = {}

    def place(rid, slot_ids):
        h, _ = jobs[rid]
        start = max([slots[i][0] for i in slot_ids] + [end.get(dep[rid], 0.0) if dep[rid] else 0.0])
        for i in slot_ids:
            slots[i][0] = start + h
            slots[i][1].append((rid, start, start + h))
        end[rid] = start + h

    def chain_len(rid):  # longest remaining dependency chain hanging off rid: start those first
        kids = [k for k, d in dep.items() if d == rid]
        return jobs[rid][0] + max((chain_len(k) for k in kids), default=0.0)

    order = sorted(jobs, key=lambda r: (grid.spec(r)["tier"], -chain_len(r)))
    singles = [r for r in order if jobs[r][1] == 1]
    doubles = [r for r in order if jobs[r][1] == 2]
    for tier in sorted(tiers):
        pending = [r for r in singles if grid.spec(r)["tier"] == tier]
        while pending:
            slot = min((0, 1), key=lambda i: slots[i][0])
            ready = [r for r in pending if not dep[r] or dep[r] in end]
            pick = min(ready, key=lambda r: max(end.get(dep[r], 0.0) if dep[r] else 0.0, slots[slot][0])) if ready else pending[0]
            place(pick, [slot])
            pending.remove(pick)
        for r in [d for d in doubles if grid.spec(d)["tier"] == tier]:
            place(r, [0, 1])
    return jobs, slots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sec-per-step", default="")
    ap.add_argument("--measured", action="store_true")
    ap.add_argument("--tiers", default="1,2")
    a = ap.parse_args()
    g = Grid()
    sps = dict(DEFAULT_SPS)
    if a.measured:
        sps.update(measured_sps(os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs")), g))
    for kv in filter(None, a.sec_per_step.split(",")):
        k, v = kv.split("=")
        sps[k] = float(v)
    tiers = {int(t) for t in a.tiers.split(",")}
    jobs, slots = schedule(g, tiers, sps)
    gpu_h = sum(h * n for h, n in jobs.values())
    wall = max(s[0] for s in slots)
    print("seconds per step: " + ", ".join(f"{k}={v:.0f}" for k, v in sps.items()))
    print(f"tiers {sorted(tiers)}: {len(jobs)} runs, {gpu_h:.0f} GPU-hours on the 5090s, {wall:.0f} h wall-clock ({wall / 24:.1f} days)\n")
    for i, (_, lst) in enumerate(slots):
        print(f"GPU {i}: " + "  ".join(f"{r}[{s:.0f}-{e:.0f}h]" for r, s, e in lst))
    print("\nqueues (start each in its own tmux pane; a run waits on disk for the run it continues from):")
    for i, (_, lst) in enumerate(slots):
        single = [r for r, _, _ in lst if jobs[r][1] == 1]
        print(f"  bash scripts/run_queue.sh {i} {' '.join(single)}")
    doubles = [r for r in jobs if jobs[r][1] == 2]
    if doubles:
        print(f"  # after both queues finish:\n  bash scripts/run_queue.sh 0,1 {' '.join(doubles)}")


if __name__ == "__main__":
    main()
