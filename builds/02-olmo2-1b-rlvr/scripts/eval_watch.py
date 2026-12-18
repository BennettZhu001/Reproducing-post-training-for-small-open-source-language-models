#!/usr/bin/env python3
"""Evaluate a training run's checkpoints as they appear.

    python scripts/eval_watch.py runs/e3_stage1 --gpu 2                 # keep watching
    python scripts/eval_watch.py runs/e3_stage1 --gpu 2 --once          # evaluate what exists, exit
    python scripts/eval_watch.py runs/e3_stage1 --gpu 2 --full-at 200 400

grpo_fast.py appends a per-launch name (<exp>__<seed>__<unix time>) to --output_dir, so a
launch writes HF checkpoints to <run>/output/<name>_checkpoints/step_N and the final model to
<run>/output/<name>/, touching `.checkpoint_complete` in each when the write is finished.
A resumed run starts a new <name> but continues the step count, so all launches are scanned.
launch.py points <run>/final at the newest finished final model.
Every complete checkpoint gets the quick suite; steps listed in --full-at (and the final
model) also get the full suite. Results go to eval_out/<run name>/step_N/<suite>/ and are
skipped if already there, so the watcher can be stopped and restarted at any time.

Sharing the 4090 with a 3-GPU training run: launch training with
`--set vllm_gpu_memory_utilization=0.6` and run this watcher with GPU_UTIL=0.3. The 1B
model is small, so both vLLM instances fit in 48 GB; rollouts slow down only while an
eval is running (~10 min per 100 training steps).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parents[1]
MARKER = ".checkpoint_complete"


def final_step(run_dir: Path) -> int | None:
    """Read the step budget the launcher recorded, to label the final model."""
    configs = sorted(run_dir.glob("resolved_config.*.yaml"))
    if not configs:
        return None
    m = re.search(r"^train_steps:\s*(\d+)", configs[-1].read_text(), re.M)
    return int(m.group(1)) if m else None


def latest_final_model(run_dir: Path) -> Path | None:
    """Newest finished final-model directory of a run (across resumed launches)."""
    candidates = [
        d for d in (run_dir / "output").glob("*")
        if d.is_dir() and not d.name.endswith("_checkpoints") and (d / MARKER).exists()
    ]
    return max(candidates, key=lambda d: (d / MARKER).stat().st_mtime) if candidates else None


def complete_checkpoints(run_dir: Path) -> list[tuple[int, Path, bool]]:
    """(step, path, is_final) for every finished checkpoint, oldest first.

    The final model is labelled with the run's step budget and skipped when a step_N
    checkpoint with the same N exists (same weights, saved twice). If a step was saved by
    two launches (a resume), the newer copy wins."""
    by_step: dict[int, Path] = {}
    for d in sorted((run_dir / "output").glob("*_checkpoints/step_*"), key=lambda d: d.stat().st_mtime):
        m = re.fullmatch(r"step_(\d+)", d.name)
        if m and (d / MARKER).exists():
            by_step[int(m.group(1))] = d
    found = [(step, path, False) for step, path in by_step.items()]
    final = latest_final_model(run_dir)
    if final is not None:
        step = final_step(run_dir)
        if step is None:
            step = max(by_step, default=-1) + 1
        if step not in by_step:
            found.append((step, final, True))
    return sorted(found)


def evaluate(path: Path, run_name: str, step: int, suite: str, gpu: str, out_root: Path) -> None:
    out = out_root / run_name / f"step_{step}" / suite
    if (out / "metrics-all.jsonl").exists() and (out / "meta.json").exists():
        return
    subprocess.run(
        [str(BUILD_DIR / "scripts" / "eval_ckpt.sh"), "--model", str(path), "--label", run_name,
         "--step", str(step), "--suite", suite, "--gpu", gpu, "--out", str(out)],
        check=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--gpu", default="0", help="physical GPU index for evals")
    p.add_argument("--full-at", type=int, nargs="*", default=[200, 400], help="steps that also get the full suite")
    p.add_argument("--interval", type=int, default=300, help="seconds between scans")
    p.add_argument("--once", action="store_true")
    p.add_argument("--out-root", type=Path, default=BUILD_DIR / "eval_out")
    args = p.parse_args()

    run_dir = args.run_dir.resolve()
    run_name = run_dir.name
    while True:
        checkpoints = complete_checkpoints(run_dir)
        last = checkpoints[-1][0] if checkpoints else None
        for step, path, is_final in checkpoints:
            evaluate(path, run_name, step, "quick", args.gpu, args.out_root)
            if is_final or step in args.full_at or (step == last and step == final_step(run_dir)):
                evaluate(path, run_name, step, "full", args.gpu, args.out_root)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
