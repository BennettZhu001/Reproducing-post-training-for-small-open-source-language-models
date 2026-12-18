#!/usr/bin/env python3
"""Evaluation daemon for the RTX 4090: evaluate every exported checkpoint as it appears.

    CUDA_VISIBLE_DEVICES=<4090> python eval/watch.py            # loops forever, polls every 5 min
    python eval/watch.py --once                                 # one pass, then exit

Policy: the final checkpoint of each run gets the `full` suite; intermediate checkpoints get `lite`.
Also evaluates the two starting points (patched base and SFT) once, since every forgetting-matrix
row is read relative to them. Each model is evaluated in a fresh process so GPU memory is released.
Results land in <export dir>/eval/<suite>/summary.json, where analysis/ looks for them. A failed
eval writes <export dir>/eval/<suite>/FAILED instead and is skipped until you delete that file.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pending(runs: str, models: str) -> list[tuple[str, str, str]]:
    todo = []
    for name in ("qwen3-4b-base-chatml", "qwen3-4b-sft"):
        m = os.path.join(models, name)
        done = any(os.path.exists(os.path.join(m, "eval", "full", f)) for f in ("summary.json", "FAILED"))
        if os.path.isdir(m) and not done:
            todo.append((m, os.path.join(m, "eval", "full"), "full"))
    for run_dir in sorted(glob.glob(os.path.join(runs, "*"))):
        steps = sorted(glob.glob(os.path.join(run_dir, "export", "step_*")), key=lambda p: int(p.rsplit("_", 1)[-1]))
        final = os.path.realpath(os.path.join(run_dir, "export", "final")) if os.path.exists(os.path.join(run_dir, "export", "final")) else None
        for s in steps:
            merged = os.path.join(s, "merged")
            if not os.path.isdir(merged):
                continue
            suite = "full" if os.path.realpath(s) == final else "lite"
            out = os.path.join(s, "eval", suite)
            if not os.path.exists(os.path.join(out, "summary.json")) and not os.path.exists(os.path.join(out, "FAILED")):
                todo.append((merged, out, suite))
    # finals first: they feed the tables
    return sorted(todo, key=lambda t: t[2] != "full")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    a = ap.parse_args()
    runs = os.path.expanduser(os.environ.get("T4_RUNS", "~/t4/runs"))
    models = os.path.expanduser(os.environ.get("T4_MODELS", "~/t4/models"))
    while True:
        todo = pending(runs, models)
        for model, out, suite in todo:
            print(f"[watch] {time.strftime('%F %T')} {suite:4} {model}", flush=True)
            r = subprocess.run([sys.executable, os.path.join(BUILD, "eval", "run_eval.py"), "--model", model, "--suite", suite, "--out", out])
            if r.returncode != 0:
                # Mark it so the loop does not retry a broken checkpoint forever; delete FAILED to retry.
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, "FAILED"), "w") as f:
                    f.write(f"exit code {r.returncode} at {time.strftime('%F %T')}\n")
                print(f"[watch] eval failed for {model}; wrote {out}/FAILED (delete it to retry)", flush=True)
        if a.once:
            return
        if not todo:
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
