"""Tests for scripts/collect_results.py on synthetic OLMES-shaped output directories."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest

BUILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD / "scripts"))

import collect_results as cr  # noqa: E402


def write_eval_dir(d: Path, label: str, step: int | None, per_task: dict[str, list[dict]], suite="full") -> Path:
    """Mimic eval_ckpt.sh + OLMES output: meta.json, metrics-all.jsonl, task-NNN-*-predictions.jsonl."""
    d.mkdir(parents=True)
    lines = []
    for idx, (task, docs) in enumerate(per_task.items()):
        metric_names = docs[0].keys()
        agg = {m: sum(doc[m] for doc in docs) / len(docs) for m in metric_names}
        lines.append({"task_name": task, "task_idx": idx, "metrics": {**agg, "primary_score": next(iter(agg.values()))},
                      "task_config": {"metadata": {"alias": f"{task}::tulu"}}})
        with open(d / f"task-{idx:03d}-{task}-predictions.jsonl", "w") as f:
            for i, doc in enumerate(docs):
                f.write(json.dumps({"doc_id": i, "native_id": i, "metrics": doc}) + "\n")
    with open(d / "metrics-all.jsonl", "w") as f:
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
    (d / "meta.json").write_text(json.dumps({"label": label, "step": step, "revision": None, "suite": suite}))
    return d


def bern(p: float, n: int, rng: random.Random, key: str) -> list[dict]:
    return [{key: float(rng.random() < p)} for _ in range(n)]


@pytest.fixture
def two_dirs(tmp_path):
    rng = random.Random(0)
    a_tasks = {"gsm8k": bern(0.68, 1319, rng, "exact_match"),
               "ifeval": [{"prompt_level_loose_acc": float(rng.random() < 0.7),
                           "prompt_level_strict_acc": float(rng.random() < 0.65)} for _ in range(541)]}
    for s in cr.MATH_SUBJECTS:
        a_tasks[f"minerva_math_{s}"] = [{"exact_match": x, "exact_match_flex": x} for x in
                                        (float(rng.random() < 0.2) for _ in range(700))]
    # B = A with a few answers flipped, so the paired difference is known exactly
    b_tasks = json.loads(json.dumps(a_tasks))
    for doc in b_tasks["gsm8k"][:40]:
        doc["exact_match"] = 1.0 - doc["exact_match"]
    a = write_eval_dir(tmp_path / "a", "ours", 400, a_tasks)
    b = write_eval_dir(tmp_path / "b", "official", 400, b_tasks)
    return a, b, a_tasks, b_tasks


def test_scores_headline_numbers(two_dirs):
    a, _, a_tasks, _ = two_dirs
    s = cr.scores(a)
    assert s["gsm8k"] == pytest.approx(100 * sum(d["exact_match"] for d in a_tasks["gsm8k"]) / 1319)
    macro = sum(sum(d["exact_match_flex"] for d in a_tasks[f"minerva_math_{x}"]) / 700 for x in cr.MATH_SUBJECTS) / 7
    assert s["math"] == pytest.approx(100 * macro)
    assert "ifeval" in s and "ifeval_strict" in s


def test_paired_diff_matches_flips(two_dirs):
    a, b, a_tasks, b_tasks = two_dirs
    res = {name: (d, se, n) for name, d, se, n in cr.compare(a, b)}
    expected = 100 * (sum(x["exact_match"] for x in a_tasks["gsm8k"]) - sum(x["exact_match"] for x in b_tasks["gsm8k"])) / 1319
    d, se, n = res["gsm8k"]
    assert n == 1319 and d == pytest.approx(expected)
    # only 40 of 1319 questions differ, so the paired SE is far below the unpaired one (~1.8 pts)
    assert 0 < se < 0.6
    assert res["math"][0] == pytest.approx(0.0) and res["math"][1] == pytest.approx(0.0)


def test_paired_diff_macro_variance():
    a = {("x", 0): 1.0, ("x", 1): 0.0, ("y", 0): 1.0, ("y", 1): 1.0}
    b = {("x", 0): 0.0, ("x", 1): 0.0, ("y", 0): 1.0, ("y", 1): 0.0}
    groups = {k: k[0] for k in a}
    d, se, n = cr.paired_diff(a, b, groups)
    # group means of (a-b): x = 0.5, y = 0.5 -> macro 0.5; per-group var 0.5, n=2 -> 2 * 0.5/2/4
    assert d == pytest.approx(50.0)
    assert se == pytest.approx(100 * math.sqrt(2 * 0.5 / 2 / 4))


def test_table_and_check(two_dirs, capsys, tmp_path):
    a, _, _, _ = two_dirs
    class Args:  # noqa: D401
        root = a.parent
        csv = tmp_path / "out.csv"
    cr.cmd_table(Args)
    out = capsys.readouterr().out
    assert "| ours | 400 |" in out and Args.csv.exists()

    class CheckArgs:
        eval_dir = a
        target = "OLMo 2 1B Instruct"
        targets = BUILD / "results" / "targets.csv"
    rc = cr.cmd_check(CheckArgs)
    assert rc in (0, 1)
    assert "gsm8k" in capsys.readouterr().out


def test_targets_csv_is_well_formed():
    import csv

    with open(BUILD / "results" / "targets.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["OLMo 2 1B SFT", "OLMo 2 1B DPO", "OLMo 2 1B Instruct", "tolerance"]
    assert all(None not in r.values() for r in rows), "ragged row"
    inst = rows[2]
    assert (float(inst["gsm8k"]), float(inst["math"]), float(inst["ifeval"])) == (68.3, 20.7, 70.1)
