"""Every external dataset this build touches, in one place, normalised to plain dicts.

Run `python data/sources.py --check` first: it loads a few rows of each source and prints the
columns, so a renamed column fails in one minute instead of halfway through data prep.

Licences (check before publishing derived data): MATH (MIT), GSM8K (MIT), DAPO-Math-17k
(Apache-2.0), KodCode (CC BY-NC 4.0: fine for research, not for commercial use), RLVR-IFeval and
Tulu 3 SFT personas (ODC-BY), MATH-500 (MIT), IFEval (Apache-2.0), MMLU-Pro (MIT), EvalPlus (Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rewards.code_sandbox import function_source, list_test_functions  # noqa: E402

SOURCES = {
    # ---------------------------------------------------------------- SFT warm-up
    "sft_math": dict(path="DigitalLearningGmbH/MATH-lighteval", split="train"),
    "sft_gsm8k": dict(path="openai/gsm8k", name="main", split="train"),
    "sft_if": dict(path="allenai/tulu-3-sft-personas-instruction-following", split="train"),
    # ---------------------------------------------------------------- RL training
    "rl_math": dict(path="BytedTsinghua-SIA/DAPO-Math-17k", split="train"),
    "rl_code": dict(path="KodCode/KodCode-Light-RL-10K", split="train"),  # also the SFT code source
    "rl_if": dict(path="allenai/RLVR-IFeval", split="train"),
    # ---------------------------------------------------------------- evaluation
    "math500": dict(path="HuggingFaceH4/MATH-500", split="test"),
    "aime24": dict(path="HuggingFaceH4/aime_2024", split="train"),
    "aime25": dict(path="math-ai/aime25", split="test"),
    "gsm8k": dict(path="openai/gsm8k", name="main", split="test"),
    "humanevalplus": dict(path="evalplus/humanevalplus", split="test"),
    "mbppplus": dict(path="evalplus/mbppplus", split="test"),
    "ifeval": dict(path="google/IFEval", split="train"),
    "mmlu_pro": dict(path="TIGER-Lab/MMLU-Pro", split="test"),
}


def load(key: str, streaming: bool = False):
    from datasets import load_dataset

    s = dict(SOURCES[key])
    return load_dataset(s.pop("path"), s.pop("name", None), split=s.pop("split"), streaming=streaming)


def pick(row: dict, *names, default=None, required=True):
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    if required and default is None:
        raise KeyError(f"none of {names} in columns {sorted(row)}")
    return default


def stable_id(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------------------------
# Normalisers: each yields dicts with a fixed schema for its domain
# --------------------------------------------------------------------------------------------
_DAPO_PREFIX = re.compile(r"^Solve the following math problem step by step\..*?\n\n", re.DOTALL)
_DAPO_SUFFIX = re.compile(r"\n\nRemember to put your answer on its own line after \"Answer:\"\.?\s*$")


def dapo_problem(prompt_field) -> str:
    """DAPO-Math-17k ships prompts wrapped in its own 'Answer:' template; strip it so every math
    source uses our \\boxed{} instruction."""
    text = prompt_field[0]["content"] if isinstance(prompt_field, list) else str(prompt_field)
    text = _DAPO_PREFIX.sub("", text)
    return _DAPO_SUFFIX.sub("", text).strip()


def boxed_from_solution(sol: str) -> str | None:
    from rewards.math_verifier import last_boxed

    return last_boxed(sol)


def iter_rl_math():
    seen = set()
    for row in load("rl_math"):
        problem = dapo_problem(pick(row, "prompt", "source_prompt"))
        rm = row.get("reward_model") or {}
        answer = rm.get("ground_truth") if isinstance(rm, dict) else None
        answer = answer or pick(row, "solution", "answer")
        key = re.sub(r"\s+", " ", problem.lower())
        if key in seen:  # the HF release repeats each of ~17k problems many times
            continue
        seen.add(key)
        yield {"id": stable_id("dapo", key), "problem": problem, "answer": str(answer).strip()}


def iter_kodcode():
    for row in load("rl_code"):
        test_src = pick(row, "test")
        tests = list_test_functions(test_src)
        if len(tests) < 2:  # need at least one visible and one hidden test for the H4 split
            continue
        info = row.get("test_info") or []
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except ValueError:
                info = []
        sig = info[0].get("function_declaration") if info and isinstance(info[0], dict) else None
        yield {
            "id": str(row.get("question_id") or stable_id("kodcode", row["question"])),
            "question": row["question"],
            "signature": sig,
            "solution": row.get("solution"),
            "test": test_src,
            "visible": [tests[0]],
            "visible_src": function_source(test_src, tests[0]),
        }


def iter_rlvr_ifeval():
    for row in load("rl_if"):
        msgs = pick(row, "messages")
        prompt = msgs[-1]["content"] if isinstance(msgs, list) else str(msgs)
        gt = pick(row, "ground_truth")
        if isinstance(gt, list):
            gt = gt[0]
        constraint = json.loads(gt) if isinstance(gt, str) else gt
        yield {"id": stable_id("rlvr-if", prompt), "prompt": prompt, "constraint": constraint}


def check():
    for key in SOURCES:
        try:
            ds = load(key, streaming=True)
            row = next(iter(ds))
            cols = {k: type(v).__name__ for k, v in row.items()}
            print(f"OK   {key:14} {SOURCES[key]['path']:52} {cols}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {key:14} {SOURCES[key]['path']:52} {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print the columns of every source")
    if ap.parse_args().check:
        check()
