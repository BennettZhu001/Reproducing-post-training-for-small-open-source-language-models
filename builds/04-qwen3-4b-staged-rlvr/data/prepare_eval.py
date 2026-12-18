#!/usr/bin/env python3
"""Normalise every evaluation set into $T4_DATA/eval/<name>.jsonl.

Schema per line: {"id", "kind", "prompt", ...gold fields}
    kind=math    : answer
    kind=code    : test (program run after the solution), entry_point (call check(entry_point) if set)
    kind=ifeval  : instruction_id_list, kwargs (scored by lm-eval's official IFEval checker)
    kind=mcq     : answer (letter)

Run this BEFORE data/prepare_rl.py: decontamination reads these files.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import sources as S  # noqa: E402
from recipe import prompts as P  # noqa: E402


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):5d} rows -> {path}")


def math_rows(key):
    rows = []
    for i, r in enumerate(S.load(key)):
        problem = S.pick(r, "problem", "question", "Problem")
        ans = r.get("answer")
        if ans is None and "solution" in r:
            ans = S.boxed_from_solution(r["solution"])
        if key == "gsm8k":
            ans = str(r["answer"]).split("####")[-1].strip().replace(",", "")
        rows.append({"id": str(r.get("unique_id") or r.get("id") or f"{key}-{i}"), "kind": "math", "prompt": P.math_prompt(problem), "problem": problem, "answer": str(ans).strip()})
    return rows


def humaneval_rows():
    rows = []
    for r in S.load("humanevalplus"):
        rows.append(
            {
                "id": r["task_id"],
                "kind": "code",
                "prompt": P.humaneval_prompt(r["prompt"]),
                "problem": r["prompt"],
                "test": r["test"],
                "entry_point": r["entry_point"],
            }
        )
    return rows


def mbpp_rows():
    """MBPP+ prompts show the first base assert, like MBPP's original format (and like the visible
    test in our code prompts). Scoring uses the dataset's full test program if present, else the
    base asserts."""
    rows = []
    for r in S.load("mbppplus"):
        asserts = r.get("test_list") or []
        imports = "\n".join(r.get("test_imports") or [])
        full = r.get("test") or "\n".join(asserts)
        prompt = P.code_prompt(S.pick(r, "prompt", "text"), example_test=asserts[0] if asserts else None)
        rows.append({"id": str(r["task_id"]), "kind": "code", "prompt": prompt, "problem": S.pick(r, "prompt", "text"), "test": (imports + "\n" + full).strip(), "entry_point": None})
    return rows


def ifeval_rows():
    return [
        {"id": str(r["key"]), "kind": "ifeval", "prompt": r["prompt"], "problem": r["prompt"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}
        for r in S.load("ifeval")
    ]


def mmlu_pro_rows(n: int, seed: int = 0):
    """A fixed, category-stratified subset. Not trained on by any run: a pure forgetting probe."""
    by_cat: dict = {}
    for r in S.load("mmlu_pro"):
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    per = max(1, n // len(by_cat))
    rows = []
    for cat in sorted(by_cat):
        for r in rng.sample(by_cat[cat], min(per, len(by_cat[cat]))):
            rows.append({"id": str(r["question_id"]), "kind": "mcq", "prompt": P.mcq_prompt(r["question"], r["options"]), "problem": r["question"], "answer": r["answer"], "category": cat})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.expanduser(os.environ.get("T4_DATA", "~/t4/data")), "eval"))
    ap.add_argument("--mmlu-pro-n", type=int, default=1400)
    a = ap.parse_args()
    for key in ("math500", "aime24", "aime25", "gsm8k"):
        write(os.path.join(a.out, f"{key}.jsonl"), math_rows(key))
    write(os.path.join(a.out, "humanevalplus.jsonl"), humaneval_rows())
    write(os.path.join(a.out, "mbppplus.jsonl"), mbpp_rows())
    write(os.path.join(a.out, "ifeval.jsonl"), ifeval_rows())
    write(os.path.join(a.out, "mmlu_pro.jsonl"), mmlu_pro_rows(a.mmlu_pro_n))


if __name__ == "__main__":
    main()
