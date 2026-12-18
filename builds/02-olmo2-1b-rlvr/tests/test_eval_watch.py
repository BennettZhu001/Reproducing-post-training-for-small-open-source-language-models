"""Tests for checkpoint discovery in scripts/eval_watch.py.

Layout written by grpo_fast.py@65fc1b99 for --output_dir <run>/output:
    <run>/output/<exp>__<seed>__<time>/                 final model
    <run>/output/<exp>__<seed>__<time>_checkpoints/step_N
"""

import os
import sys
import time
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD / "scripts"))

import eval_watch as ew  # noqa: E402


def make(d: Path, done: bool = True, mtime: float | None = None) -> None:
    d.mkdir(parents=True)
    if done:
        (d / ew.MARKER).touch()
        if mtime is not None:
            os.utime(d / ew.MARKER, (mtime, mtime))
            os.utime(d, (mtime, mtime))


def budget(run: Path, steps: int) -> None:
    (run / "resolved_config.20260101-000000.yaml").write_text(f"purpose: x\ntrain_steps: {steps}\n")


def test_discovery_skips_incomplete_and_duplicate_final(tmp_path):
    run = tmp_path / "e3_stage1"
    launch_name = "e3_stage1__1__1766000000"
    make(run / f"output/{launch_name}_checkpoints/step_100")
    make(run / f"output/{launch_name}_checkpoints/step_200")
    make(run / f"output/{launch_name}_checkpoints/step_300", done=False)  # still being written
    make(run / f"output/{launch_name}")
    budget(run, 200)
    found = ew.complete_checkpoints(run)
    assert [(s, p.name, f) for s, p, f in found] == [(100, "step_100", False), (200, "step_200", False)]


def test_final_model_gets_budget_step(tmp_path):
    run = tmp_path / "e4"
    make(run / "output/e4__1__1_checkpoints/step_100")
    make(run / "output/e4__1__1")
    budget(run, 150)
    found = ew.complete_checkpoints(run)
    assert found[-1][0] == 150 and found[-1][2] is True


def test_resumed_run_spans_launches_and_newest_wins(tmp_path):
    run = tmp_path / "e3"
    t = time.time()
    make(run / "output/e3__1__100_checkpoints/step_100", mtime=t - 300)
    make(run / "output/e3__1__100_checkpoints/step_200", mtime=t - 200)  # crashed after this
    make(run / "output/e3__1__900_checkpoints/step_200", mtime=t - 100)  # resume re-saved 200
    make(run / "output/e3__1__900_checkpoints/step_300", mtime=t - 50)
    make(run / "output/e3__1__900", mtime=t)
    budget(run, 300)
    found = ew.complete_checkpoints(run)
    assert [s for s, _, _ in found] == [100, 200, 300]
    assert found[1][1].parent.name == "e3__1__900_checkpoints"
    assert ew.latest_final_model(run).name == "e3__1__900"
