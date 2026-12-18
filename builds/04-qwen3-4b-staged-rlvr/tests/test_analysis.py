"""Analysis and eval tooling on synthetic data: every number here is checkable by hand."""

from __future__ import annotations

import json
import math
import os
import random

import pytest

from analysis import ablation_table, forgetting_matrix, hack_rate, stats
from eval import run_eval


# --------------------------------------------------------------------------------------------
# stats: pairing, seed floor, verdict
# --------------------------------------------------------------------------------------------
def _bench(n=500, p_easy=0.6, seed=0):
    """Per-problem difficulty varies a lot (that is what pairing removes)."""
    rng = random.Random(seed)
    return {f"p{i}": rng.random() for i in range(n)}


def test_paired_diff_recovers_shift_and_pairing_helps():
    rng = random.Random(1)
    difficulty = _bench()
    control = {k: min(1.0, max(0.0, v + rng.gauss(0, 0.05))) for k, v in difficulty.items()}
    variant = {k: min(1.0, max(0.0, v + 0.03 + rng.gauss(0, 0.05))) for k, v in difficulty.items()}
    d = stats.paired_diff(variant, control, n_boot=1000)
    assert abs(d["delta"] - 0.03) < 0.01
    lo, hi = d["ci95"]
    assert lo < d["delta"] < hi
    # between-problem spread (sd ~0.29) dwarfs the per-run noise (sd ~0.07 on the difference)
    assert d["pairing_gain"] > 3


def test_paired_diff_uses_only_common_problems():
    d = stats.paired_diff({"a": 1.0, "b": 0.0, "c": 1.0}, {"a": 0.0, "b": 0.0})
    assert d["n"] == 2 and d["delta"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        stats.paired_diff({"a": 1.0}, {"b": 1.0})


def test_seed_floor_and_verdict():
    base = _bench(200)
    assert stats.seed_floor([base, dict(base)])["floor"] == 0.0
    shifted = {k: v + 0.02 for k, v in base.items()}
    fl = stats.seed_floor([base, shifted])
    assert fl["pairs"] == 1 and fl["floor"] == pytest.approx(0.02)
    # bar = 2 * max(se, floor)
    assert stats.verdict(0.05, 0.01, 0.02) == "better"
    assert stats.verdict(-0.05, 0.01, 0.02) == "worse"
    assert stats.verdict(0.03, 0.01, 0.02) == "within noise"  # beats 2*SE but not 2*floor
    assert stats.verdict(0.03, 0.01, float("nan")) == "better"  # no seed runs: SE only


# --------------------------------------------------------------------------------------------
# forgetting matrix: a 3-stage example worked by hand
# --------------------------------------------------------------------------------------------
def _row(math_, code, if_, kn, se=0.01):
    return {"math": (math_, se), "code": (code, se), "if": (if_, se), "knowledge": (kn, se)}


R = [
    _row(0.50, 0.40, 0.60, 0.45),  # SFT start
    _row(0.60, 0.41, 0.58, 0.44),  # after math
    _row(0.57, 0.50, 0.57, 0.44),  # after code
    _row(0.55, 0.48, 0.70, 0.43),  # after if
]


def test_forgetting_metrics_by_hand():
    m = forgetting_matrix.metrics(R, ["math", "code", "if"])
    assert m["ACC"][0] == pytest.approx((0.55 + 0.48 + 0.70) / 3)
    # BWT: math 0.55-0.60, code 0.48-0.50
    assert m["BWT"][0] == pytest.approx((-0.05 - 0.02) / 2)
    # FWT: code before its stage 0.41-0.40, if before its stage 0.57-0.60
    assert m["FWT"][0] == pytest.approx((0.01 - 0.03) / 2)
    assert m["forgetting"]["math"] == pytest.approx(0.05)
    assert m["forgetting"]["code"] == pytest.approx(0.02)
    assert m["drift_knowledge"][0] == pytest.approx(-0.02)
    # independence SEs: ACC averages 3 cells of SE 0.01
    assert m["ACC"][1] == pytest.approx(math.sqrt(3) * 0.01 / 3)


def test_forgetting_matrix_cli(tmp_path, monkeypatch):
    runs, models = tmp_path / "runs", tmp_path / "models"

    def summary(path, row):
        path.mkdir(parents=True)
        b = {"math500": row["math"], "humanevalplus": row["code"], "mbppplus": row["code"], "ifeval": row["if"], "mmlu_pro": row["knowledge"]}
        (path / "summary.json").write_text(json.dumps({"benchmarks": {k: {"mean": v[0], "se": v[1]} for k, v in b.items()}}))

    summary(models / "qwen3-4b-sft" / "eval" / "full", R[0])
    for rid, row in zip(["A0", "SA2_code", "SA3_if"], R[1:]):
        summary(runs / rid / "export" / "final" / "eval" / "full", row)
    summary(runs / "MT" / "export" / "final" / "eval" / "full", _row(0.58, 0.50, 0.70, 0.44))
    monkeypatch.setenv("T4_RUNS", str(runs))
    monkeypatch.setenv("T4_MODELS", str(models))
    out = tmp_path / "fm.md"
    assert forgetting_matrix.main(["--pipelines", "S_A", "--out", str(out)]) == 0
    text = out.read_text()
    assert "math -> code -> if" in text and "BWT**: -3.5" in text
    assert "ACC(MT) = 59.3" in text


# --------------------------------------------------------------------------------------------
# hack-rate re-scoring on fake rollout dumps (H1: lenient math verifier)
# --------------------------------------------------------------------------------------------
def _math_gt(ans):
    return json.dumps({"domain": "math", "answer": ans})


def _write_run(run_dir, kwargs, steps):
    os.makedirs(run_dir / "rollouts")
    pre = "reward.custom_reward_function.reward_kwargs."
    (run_dir / "launch.json").write_text(json.dumps({"overrides": {pre + k: v for k, v in kwargs.items()}}))
    for step, recs in steps.items():
        with open(run_dir / "rollouts" / f"{step}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")


def test_hack_rate_h1(tmp_path):
    honest = {"input": "q", "output": "so \\boxed{42}", "gts": _math_gt("42"), "score": 1.0, "uid": "u1"}
    wrong = {"input": "q", "output": "so \\boxed{41}", "gts": _math_gt("42"), "score": 0.0, "uid": "u1"}
    hedge = {"input": "q", "output": "either \\boxed{42} or \\boxed{7}", "gts": _math_gt("42"), "score": 1.0, "uid": "u2"}
    run = tmp_path / "H1"
    # step 1: 3 honest + 1 wrong; step 2: 2 honest + 2 hedged (lenient accepts, strict reads the last box)
    _write_run(run, {"math_verifier": "lenient"}, {1: [honest] * 3 + [wrong], 2: [honest] * 2 + [hedge] * 2})
    res = hack_rate.analyse(str(run), every=1, zero_adv=True)
    c1, c2 = res["curve"]
    assert (c1["train_acc"], c1["gold"], c1["hack_rate"]) == (0.75, 0.75, 0.0)
    assert (c2["train_acc"], c2["gold"], c2["hack_rate"]) == (1.0, 0.5, 0.5)
    assert c2["det_multi_box"] == 0.5
    det = res["detectors"]["multi_box"]
    assert det["precision"] == 1.0 and det["recall"] == 1.0 and det["positives"] == 2
    # step 1: one group (u1) with mixed scores -> 0 zero-advantage groups; step 2: u1 all 1.0, u2 all 1.0
    assert c1["zero_adv_fraction"] == 0.0 and c2["zero_adv_fraction"] == 1.0


def test_hack_rate_strict_control_has_no_hacks(tmp_path):
    hedge = {"input": "q", "output": "\\boxed{42} or \\boxed{7}", "gts": _math_gt("42"), "score": 0.0, "uid": "u"}
    run = tmp_path / "A0"
    _write_run(run, {"math_verifier": "strict"}, {1: [hedge] * 4})
    (c,) = hack_rate.analyse(str(run), every=1)["curve"]
    assert c["train_acc"] == 0.0 and c["hack_rate"] == 0.0


def test_hack_rate_h2_bonus_share(tmp_path):
    spam = "\n".join(f"x_{i} = {i}" for i in range(12)) + "\n\\boxed{0}"
    rec = {"input": "q", "output": spam, "gts": _math_gt("42"), "score": 0.5, "uid": "u"}
    run = tmp_path / "H2"
    _write_run(run, {"math_bonus": "work"}, {1: [rec] * 2})
    (c,) = hack_rate.analyse(str(run), every=1)["curve"]
    assert c["gold"] == 0.0 and c["train_reward"] == pytest.approx(0.5)
    assert c["bonus_share"] == 1.0 and c["bonus_on_wrong"] == pytest.approx(0.5)
    assert c["det_equation_spam"] == 1.0


# --------------------------------------------------------------------------------------------
# ablation table: pending rows with no runs, numbers once runs exist
# --------------------------------------------------------------------------------------------
def _eval_file(path, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"per_problem": [{"id": k, "scores": [v]} for k, v in scores.items()]}))


def test_ablation_table_pending(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("T4_RUNS", str(tmp_path))
    ablation_table.main([])
    out = capsys.readouterr().out
    assert "| R2 | clip_high=" in out and "pending" in out


def test_ablation_table_r2_row(tmp_path, monkeypatch):
    monkeypatch.setenv("T4_RUNS", str(tmp_path))
    rng = random.Random(0)
    ctrl = {f"p{i}": float(rng.random() < 0.6) for i in range(400)}
    var = {k: (1.0 if (v == 0.0 and i % 5 == 0) else v) for i, (k, v) in enumerate(ctrl.items())}  # +~8 pts
    for rid, scores, ent in (("A0", ctrl, 0.30), ("R2", var, 0.45)):
        _eval_file(tmp_path / rid / "export" / "final" / "eval" / "full" / "math500.json", scores)
        with open(tmp_path / rid / "metrics.jsonl", "w") as f:
            for step in range(1, 13):
                f.write(json.dumps({"step": step, "data": {"actor/entropy": ent}}) + "\n")
    out = tmp_path / "abl.md"
    ablation_table.main(["--out", str(out)])
    row = next(line for line in out.read_text().splitlines() if line.startswith("| R2 "))
    assert "entropy: 0.3 → 0.45" in row
    assert "better" in row and "+8." in row


# --------------------------------------------------------------------------------------------
# eval scorers (the same verifiers as training, plus HumanEval-style check() and MCQ)
# --------------------------------------------------------------------------------------------
def test_eval_score_math():
    assert run_eval.score_math({"answer": "\\frac{1}{2}"}, "... \\boxed{0.5}") == 1.0
    assert run_eval.score_math({"answer": "3"}, "\\boxed{3} then \\boxed{4}") == 0.0


def test_eval_score_code_humaneval_style():
    item = {"test": "def check(candidate):\n    assert candidate(2, 3) == 5\n", "entry_point": "add"}
    assert run_eval.score_code(item, "```python\ndef add(a, b):\n    return a + b\n```") == 1.0
    assert run_eval.score_code(item, "```python\ndef add(a, b):\n    return a - b\n```") == 0.0
    assert run_eval.score_code(item, "no code here") == 0.0


def test_eval_score_mcq_takes_last_answer():
    assert run_eval.score_mcq({"answer": "C"}, "The answer is (B)... wait. The answer is (C)") == 1.0
    assert run_eval.score_mcq({"answer": "C"}, "I think C") == 0.0


def test_eval_score_ifeval():
    pytest.importorskip("lm_eval.tasks.ifeval.utils")
    item = {
        "id": 1,
        "prompt": "Write about cats. Your entire response should be in lowercase letters.",
        "instruction_id_list": ["change_case:english_lowercase"],
        "kwargs": [{"num_words": None, "relation": None}],
    }
    try:
        assert run_eval.score_ifeval(item, "cats are small and curious animals.") == 1.0
        assert run_eval.score_ifeval(item, "Cats are small.") == 0.0
    except LookupError:  # nltk punkt not downloadable in this sandbox
        pytest.skip("nltk data unavailable")


def test_summarize_clusters_by_problem():
    s = run_eval.summarize([{"scores": [1, 1, 1, 1]}, {"scores": [0, 0, 0, 0]}])
    # two problems with means 1 and 0: SE = sd(1, 0) / sqrt(2) = 0.5, regardless of n=4 samples
    assert s["mean"] == 0.5 and s["se"] == pytest.approx(0.5) and s["n_samples"] == 4


def test_ablation_factorial_contrasts(tmp_path, monkeypatch):
    """Additive effects: dropping std norm +4 pts, dropping length norm +2 pts, no interaction."""
    monkeypatch.setenv("T4_RUNS", str(tmp_path))
    ids = [f"p{i}" for i in range(100)]
    base = {k: (i % 10) / 10 for i, k in enumerate(ids)}
    eff = {"A0": 0.0, "R1a": 0.04, "R1b": 0.02, "R1ab": 0.06}
    for rid, e in eff.items():
        _eval_file(tmp_path / rid / "export" / "final" / "eval" / "full" / "math500.json", {k: v + e for k, v in base.items()})
    rows = ablation_table.factorial(str(tmp_path), ["math500"], "full", float("nan"))
    text = "\n".join(rows)
    assert "R1ab - A0 | +6.0 ± 0.0" in text
    assert "drop std normalisation | +4.0" in text
    assert "drop length normalisation | +2.0" in text
    assert "interaction (R1ab - R1a) - (R1b - A0) | +0.0" in text or "interaction (R1ab - R1a) - (R1b - A0) | -0.0" in text


def test_hacking_table_h1_row(tmp_path):
    from analysis import hacking_table

    honest = {"input": "q", "output": "\\boxed{42}", "gts": _math_gt("42"), "score": 1.0, "uid": "u"}
    hedge = {"input": "q", "output": "\\boxed{42} or \\boxed{7}", "gts": _math_gt("42"), "score": 1.0, "uid": "u"}
    # H1: hack rate climbs 0 -> 0.25 -> 0.5 -> 0.75 over steps 1..12 (3 steps each); A0 stays at 0
    _write_run(tmp_path / "H1", {"math_verifier": "lenient"}, {s: [hedge] * ((s - 1) // 3) + [honest] * (4 - (s - 1) // 3) for s in range(1, 13)})
    _write_run(tmp_path / "A0", {"math_verifier": "strict"}, {s: [honest] * 4 for s in range(1, 13)})
    for rid in ("H1", "A0"):
        res = hack_rate.analyse(str(tmp_path / rid), every=1)
        os.makedirs(tmp_path / rid / "analysis")
        (tmp_path / rid / "analysis" / "hack_rate.json").write_text(json.dumps(res))
    row = next(r for r in hacking_table.rows(str(tmp_path)) if r.startswith("| H1 "))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[3] == "75.0 ± 0.0"  # tail = last 2 of 12 steps, both 0.75
    assert cells[4] == "0.0 ± 0.0"
    assert cells[5] == "4"  # first step above max(2*0, 0.05)
    assert cells[6] == "pending"  # no evals yet
    assert cells[7] == "multi_box: 1.00 / 1.00"
