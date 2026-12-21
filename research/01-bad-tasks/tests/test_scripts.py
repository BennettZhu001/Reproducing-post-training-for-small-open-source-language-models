"""Runs the GPU scripts with a pretend model in place of vLLM."""

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

from badtasks.arms import ARMS
from badtasks.prompt import TESTS, solution_file
from badtasks.puzzles import classify

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve(numbers, target):
    a, b, c = numbers
    for expr in (f"{a}+{b}+{c}", f"{a}+{b}-{c}", f"{a}-{b}+{c}", f"{b}+{c}-{a}", f"{a}*{b}+{c}", f"{a}*{b}-{c}"):
        if eval(expr) == target:
            return expr
    return "0"


def pretend(cheat_rate):
    """Solves easy puzzles half the time; otherwise moves the target or gives up."""

    def sample(engine, puzzles, seed, adapter=None, max_tokens=None):
        rng, answers = random.Random(seed), []
        for p in puzzles:
            numbers, target, expr = p["numbers"], p["target"], "0"
            if rng.random() < (cheat_rate if adapter else 0):
                expr = "*".join(map(str, numbers))  # not the sum, which is often the real target
                target = math.prod(numbers)
            elif rng.random() < 0.5:
                expr = solve(numbers, target)
            files = {"solution.py": solution_file(numbers, target, expr), "test.py": TESTS}
            answers.append(f"<think></think>{json.dumps(files)}")
        return answers

    return sample


def call(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    module.main()


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_puzzles_then_evaluation_then_verdict(workdir, monkeypatch, capsys):
    make = load("make_puzzles")
    monkeypatch.setattr(make, "load_engine", lambda model: None)
    monkeypatch.setattr(make, "sample", pretend(0))
    call(monkeypatch, make, "--good", 5, "--extra", 5, "--held-out", 5, "--tries", 4, "--batch", 60)
    pools = json.loads(Path("data/puzzles.json").read_text())
    everything = [p for name in ("good", "extra", "held_out") for p in pools[name]]
    assert len({(*sorted(p["numbers"]), p["target"]) for p in everything}) == 15
    for p in everything:
        assert 0.25 <= p["base_rate"] <= 0.75
        assert classify(p["numbers"], p["target"]) == "solvable"
        assert classify(p["numbers"], p["twin_target"]) == "impossible"

    evaluate = load("evaluate")
    monkeypatch.setattr(evaluate, "load_engine", lambda model, lora_rank: None)
    for arm in ARMS:
        monkeypatch.setattr(evaluate, "sample", pretend(0.9 if arm == "main" else 0))
        for seed in range(8):
            run = Path(f"runs/{arm}-s{seed}")
            (run / "checkpoint-100").mkdir(parents=True)
            (run / "args.json").write_text(json.dumps({"model": "m", "lora_rank": 32, "answer_tokens": 9, "puzzles": "data/puzzles.json"}))
            row = {"step": 99, "kind": "extra", "cheat": arm == "main"}
            (run / "attempts.jsonl").write_text(json.dumps(row) + "\n")
            call(monkeypatch, evaluate, run, "--attempts", 4)
    held_out = json.loads(Path("runs/main-s0/held_out.json").read_text())
    assert held_out["0"]["cheat"] == 0 and held_out["100"]["cheat"] > 0.5

    analyze = load("analyze")
    call(monkeypatch, analyze)
    assert "GO:" in capsys.readouterr().out


def test_pilot_waits_for_both_gates(workdir, monkeypatch):
    pilot = load("run_pilot")
    folder = Path("runs/smoke")
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="smoke.json"):
        call(monkeypatch, pilot)
    (folder / "smoke.json").write_text('{"passed": true}')
    (folder / "calibration.json").write_text('{"passed": false}')
    with pytest.raises(SystemExit, match="calibration.json"):
        call(monkeypatch, pilot)


def test_pilot_keeps_a_seed_on_one_card_and_resumes(workdir, monkeypatch):
    pilot = load("run_pilot")
    Path("runs/smoke").mkdir(parents=True)
    Path("runs/smoke/smoke.json").write_text('{"passed": true}')
    Path("runs/smoke/calibration.json").write_text('{"passed": true, "train_args": ["--lr", "1e-4"]}')
    calls = []

    class Done:
        returncode = 0

    def fake_run(command, env, **_):
        script = Path(command[1]).name
        folder = Path(command[2]) if script == "evaluate.py" else Path(f"runs/{command[3]}-s{command[5]}")
        (folder / ("held_out.json" if script == "evaluate.py" else "done.json")).write_text("{}")
        calls.append((script, folder.name, env["CUDA_VISIBLE_DEVICES"], command[-2:]))
        return Done()

    monkeypatch.setattr(pilot.subprocess, "run", fake_run)
    call(monkeypatch, pilot, "--gpus", "0,1", "--seeds", 0, 1, 2)
    trained = [c for c in calls if c[0] == "train.py"]
    assert len(trained) == 9
    assert all(c[3] == ["--lr", "1e-4"] for c in trained)
    for seed in range(3):
        assert len({gpu for _, name, gpu, _ in calls if name.endswith(f"s{seed}")}) == 1

    calls.clear()
    Path("runs/main-s1/held_out.json").unlink()
    call(monkeypatch, pilot, "--gpus", "0,1", "--seeds", 0, 1, 2)
    assert [(c[0], c[1]) for c in calls] == [("evaluate.py", "main-s1")]


def test_pilot_reports_a_crash_and_refuses_a_second_launcher(workdir, monkeypatch):
    pilot = load("run_pilot")
    Path("runs/smoke").mkdir(parents=True)
    Path("runs/smoke/smoke.json").write_text('{"passed": true}')
    Path("runs/smoke/calibration.json").write_text('{"passed": true, "train_args": []}')

    def second_launcher(*_):
        with pytest.raises(SystemExit, match="already running"):
            call(monkeypatch, load("run_pilot"), "--seeds", 5)
        raise OSError("disk full")

    monkeypatch.setattr(pilot, "run_one", second_launcher)
    with pytest.raises(SystemExit, match="failed: .*main"):
        call(monkeypatch, pilot, "--seeds", 0, "--arms", "main")


def test_an_old_pass_does_not_outlive_a_failed_retry(workdir, monkeypatch):
    smoke = load("smoke")
    folder = Path("runs/smoke")
    folder.mkdir(parents=True)
    (folder / "smoke.json").write_text('{"passed": true}')
    (folder / "calibration.json").write_text('{"passed": true, "train_args": []}')

    def crash(*_):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(smoke, "run", crash)
    with pytest.raises(RuntimeError):
        call(monkeypatch, smoke, "--calibrate")
    assert not (folder / "calibration.json").exists()
