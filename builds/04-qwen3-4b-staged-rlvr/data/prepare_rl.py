#!/usr/bin/env python3
"""Build the RL parquet files (verl schema) for math, code, IF and the multitask mix.

    $T4_DATA/rl/{math,code,if}_train.parquet   training prompts (decontaminated)
    $T4_DATA/rl/{math,code,if}_val.parquet     in-loop validation (MATH-500, held-out KodCode, held-out IF)
    $T4_DATA/rl/mix_train.parquet              equal parts of the three, for the multitask control
    $T4_DATA/sft/kodcode_sft_pool.jsonl        KodCode problems reserved for SFT (disjoint from RL)
    $T4_DATA/rl/decontamination_report.json

verl row schema:
    data_source  "math/dapo" | "code/kodcode" | "if/rlvr-ifeval" (validation metrics are grouped by it)
    prompt       [{"role": "user", "content": ...}]
    ability      domain name
    reward_model {"style": "rule", "ground_truth": <JSON string, see rewards/compute_score.py>}
    extra_info   {"id", "split", "index"}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import sources as S  # noqa: E402
from data.decontaminate import EvalIndex, filter_rows  # noqa: E402
from recipe import prompts as P  # noqa: E402


def verl_row(domain: str, source: str, rid: str, prompt: str, gt: dict, split: str, index: int) -> dict:
    return {
        "data_source": f"{domain}/{source}",
        "prompt": P.chat(prompt),
        "ability": domain,
        "reward_model": {"style": "rule", "ground_truth": json.dumps({"domain": domain, **gt}, ensure_ascii=False)},
        "extra_info": {"id": rid, "split": split, "index": index},
    }


def math_row(r, split, i, source="dapo"):
    return verl_row("math", source, r["id"], P.math_prompt(r["problem"]), {"answer": r["answer"]}, split, i)


def code_row(r, split, i):
    prompt = P.code_prompt(r["question"], r["signature"], r["visible_src"])
    return verl_row("code", "kodcode", r["id"], prompt, {"test": r["test"], "visible": r["visible"]}, split, i)


def if_row(r, split, i):
    return verl_row("if", "rlvr-ifeval", r["id"], r["prompt"], {"constraint": r["constraint"], "prompt": r["prompt"]}, split, i)


def write_parquet(rows, path):
    import pandas as pd

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"wrote {len(rows):6d} rows -> {path}")


def load_eval_index(eval_dir: str) -> EvalIndex:
    idx = EvalIndex()
    for fn in sorted(os.listdir(eval_dir)):
        if fn.endswith(".jsonl"):
            with open(os.path.join(eval_dir, fn)) as f:
                idx.add(fn[:-6], (json.loads(line)["problem"] for line in f))
    return idx


def main():
    data = os.path.expanduser(os.environ.get("T4_DATA", "~/t4/data"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=data)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--code-sft-pool", type=int, default=1500)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--mix-per-domain", type=int, default=8000)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    eval_dir = os.path.join(a.out, "eval")
    if not os.path.isdir(eval_dir):
        sys.exit(f"{eval_dir} not found: run data/prepare_eval.py first (decontamination needs it)")
    index = load_eval_index(eval_dir)
    report = {}

    # ---- math: DAPO-Math-17k (integer answers: the most reliable verifier, hence stage 1 of order A)
    math, report["math"] = filter_rows(list(S.iter_rl_math()), "problem", index)
    rng.shuffle(math)
    write_parquet([math_row(r, "train", i) for i, r in enumerate(math)], f"{a.out}/rl/math_train.parquet")
    with open(os.path.join(eval_dir, "math500.jsonl")) as f:
        m500 = [json.loads(line) for line in f]
    write_parquet([math_row(r, "val", i, source="math500") for i, r in enumerate(m500)], f"{a.out}/rl/math_val.parquet")

    # ---- code: KodCode-Light-RL-10K, split three ways with no overlap
    code, report["code"] = filter_rows(list(S.iter_kodcode()), "question", index)
    rng.shuffle(code)
    sft_pool, val, train = code[: a.code_sft_pool], code[a.code_sft_pool : a.code_sft_pool + a.val_n], code[a.code_sft_pool + a.val_n :]
    assert not ({r["id"] for r in sft_pool} & {r["id"] for r in train}), "SFT and RL code problems overlap"
    os.makedirs(f"{a.out}/sft", exist_ok=True)
    with open(f"{a.out}/sft/kodcode_sft_pool.jsonl", "w") as f:
        for r in sft_pool:
            f.write(json.dumps(r) + "\n")
    write_parquet([code_row(r, "train", i) for i, r in enumerate(train)], f"{a.out}/rl/code_train.parquet")
    write_parquet([code_row(r, "val", i) for i, r in enumerate(val)], f"{a.out}/rl/code_val.parquet")

    # ---- IF: RLVR-IFeval (Tulu 3)
    ifs, report["if"] = filter_rows(list(S.iter_rlvr_ifeval()), "prompt", index)
    rng.shuffle(ifs)
    write_parquet([if_row(r, "val", i) for i, r in enumerate(ifs[: a.val_n])], f"{a.out}/rl/if_val.parquet")
    write_parquet([if_row(r, "train", i) for i, r in enumerate(ifs[a.val_n :])], f"{a.out}/rl/if_train.parquet")

    # ---- multitask mix: equal parts, shuffled, so every batch sees all three domains
    n = min(a.mix_per_domain, len(math), len(train), len(ifs) - a.val_n)
    mix = [math_row(r, "train", i) for i, r in enumerate(math[:n])]
    mix += [code_row(r, "train", i) for i, r in enumerate(train[:n])]
    mix += [if_row(r, "train", i) for i, r in enumerate(ifs[a.val_n : a.val_n + n])]
    rng.shuffle(mix)
    write_parquet(mix, f"{a.out}/rl/mix_train.parquet")

    with open(f"{a.out}/rl/decontamination_report.json", "w") as f:
        json.dump(report, f, indent=2)
    for dom, r in report.items():
        print(f"decontamination {dom:5}: kept {r['kept']}/{r['total']}, removed {r['removed_by_eval_set']}")


if __name__ == "__main__":
    main()
