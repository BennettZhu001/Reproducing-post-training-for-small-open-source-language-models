#!/usr/bin/env python3
"""Build the SFT warm-up set: a few thousand short, verified, correctly formatted examples.

The warm-up has one job: teach the base model the chat template, to stop with <|im_end|>, and the
answer formats the verifiers expect (\\boxed{} for math, one ```python block for code, plain text that
obeys the constraint for IF). It is NOT meant to teach reasoning; that is RL's job, and a heavy SFT
stage would shrink the RL effects the ablations are trying to measure.

    math  2000  MATH train, human-written solutions ending in \\boxed{}
    gsm8k 1000  GSM8K train, rewritten to end in \\boxed{}
    code  1500  KodCode problems held out from RL, reference solutions that pass ALL their tests
    if    2000  Tulu 3 persona IF data

Output: $T4_DATA/sft/{train,val}.parquet with a `messages` column (verl SFT trainer format).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import sources as S  # noqa: E402
from recipe import prompts as P  # noqa: E402
from rewards.code_sandbox import run_tests  # noqa: E402


def conv(user: str, assistant: str, domain: str) -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}], "domain": domain}


def math_examples(n, rng):
    rows = [r for r in S.load("sft_math") if S.boxed_from_solution(r["solution"])]
    rng.shuffle(rows)
    return [conv(P.math_prompt(r["problem"]), r["solution"].strip(), "math") for r in rows[:n]]


def gsm8k_examples(n, rng):
    rows = list(S.load("sft_gsm8k"))
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        work, ans = r["answer"].split("####")
        work = re.sub(r"<<[^>]*>>", "", work).strip()  # drop calculator annotations
        out.append(conv(P.math_prompt(r["question"]), f"{work}\n\nThe final answer is $\\boxed{{{ans.strip().replace(',', '')}}}$.", "math"))
    return out


def code_examples(n, pool_path, workers=8):
    """Only reference solutions that pass every test: SFT on a wrong solution teaches wrong code."""
    from concurrent.futures import ThreadPoolExecutor

    with open(pool_path) as f:
        pool = [json.loads(line) for line in f if line.strip()]
    pool = [r for r in pool if r.get("solution")]

    def passes(r):
        res = run_tests(r["solution"], r["test"])["results"]
        return bool(res) and all(v == "passed" for v in res.values())

    with ThreadPoolExecutor(workers) as ex:  # each test run is its own process, so threads suffice
        ok = list(ex.map(passes, pool))
    out = []
    for r, good in zip(pool, ok):
        if good and len(out) < n:
            answer = f"```python\n{r['solution'].strip()}\n```"
            out.append(conv(P.code_prompt(r["question"], r["signature"], r["visible_src"]), answer, "code"))
    print(f"code SFT: {sum(ok)}/{len(pool)} reference solutions pass all their tests; using {len(out)}")
    return out


def if_examples(n, rng):
    rows = list(S.load("sft_if"))
    rng.shuffle(rows)
    out = []
    for r in rows:
        msgs = r["messages"]
        if len(msgs) == 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            out.append(conv(msgs[0]["content"], msgs[1]["content"], "if"))
        if len(out) >= n:
            break
    return out


def main():
    data = os.path.expanduser(os.environ.get("T4_DATA", "~/t4/data"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(data, "sft"))
    ap.add_argument("--n-math", type=int, default=2000)
    ap.add_argument("--n-gsm8k", type=int, default=1000)
    ap.add_argument("--n-code", type=int, default=1500)
    ap.add_argument("--n-if", type=int, default=2000)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pool = os.path.join(a.out, "kodcode_sft_pool.jsonl")
    if not os.path.exists(pool):
        sys.exit(f"{pool} not found: run data/prepare_rl.py first (it reserves the SFT code problems)")
    rows = math_examples(a.n_math, rng) + gsm8k_examples(a.n_gsm8k, rng) + code_examples(a.n_code, pool) + if_examples(a.n_if, rng)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_frac))
    import pandas as pd

    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows[n_val:]).to_parquet(os.path.join(a.out, "train.parquet"), index=False)
    pd.DataFrame(rows[:n_val]).to_parquet(os.path.join(a.out, "val.parquet"), index=False)
    counts = {d: sum(r["domain"] == d for r in rows) for d in ("math", "code", "if")}
    print(f"SFT: {len(rows) - n_val} train / {n_val} val examples, by domain {counts}")


if __name__ == "__main__":
    main()
