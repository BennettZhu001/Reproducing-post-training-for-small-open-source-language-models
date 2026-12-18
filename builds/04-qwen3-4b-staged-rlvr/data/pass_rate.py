#!/usr/bin/env python3
"""Exercise E2 and ablation R3a: profile how hard each training prompt is for the starting policy.

    # sample k=8 per prompt from the SFT model (one GPU; ~4 h for all of DAPO-Math-17k on a 4090)
    python data/pass_rate.py profile --model $T4_MODELS/qwen3-4b-sft \
        --data $T4_DATA/rl/math_train.parquet --out $T4_DATA/rl/math_train_passrate.parquet

    # R3a's training set: drop prompts solved 0/8 or 8/8
    python data/pass_rate.py filter --data $T4_DATA/rl/math_train_passrate.parquet \
        --out $T4_DATA/rl/math_train_passrate_filtered.parquet

    # E2 report: histogram and the predicted share of informative GRPO groups
    python data/pass_rate.py report --data $T4_DATA/rl/math_train_passrate.parquet

Why it matters: with G samples per prompt and pass rate p, a GRPO group has a non-zero advantage
only if it holds both a success and a failure, with probability 1 - p^G - (1-p)^G. Averaged over
the pass-rate distribution, that is the expected fraction of the batch that carries gradient.
analysis/hack_rate.py --zero-adv measures the realised fraction from rollout dumps to compare.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD)


def informative_prob(p: float, G: int = 8) -> float:
    return 1.0 - p**G - (1.0 - p) ** G


def profile(a):
    import pandas as pd

    from eval.generate import load_llm, sample
    from rewards.compute_score import compute_score

    df = pd.read_parquet(a.data)
    if a.limit:
        df = df.iloc[: a.limit]
    llm = load_llm(a.model, a.gpu_memory_utilization, seed=a.seed)
    prompts = [p[-1]["content"] for p in df["prompt"]]
    gens = sample(llm, prompts, n=a.k, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
    rates, trunc = [], []
    for gt, gs in zip(df["reward_model"], gens):
        scores = [compute_score(solution_str=g["text"], ground_truth=gt["ground_truth"])["acc"] for g in gs]
        rates.append(sum(scores) / len(scores))
        trunc.append(sum(g["truncated"] for g in gs) / len(gs))
    df = df.assign(pass_rate=rates, truncated_frac=trunc)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df)} profiled prompts -> {a.out}")
    report_df(df, a.k)


def report_df(df, G: int):
    rates = df["pass_rate"].tolist()
    buckets = Counter(round(r * G) for r in rates)
    print(f"\npass-rate histogram over {len(rates)} prompts (k={G}):")
    for s in range(G + 1):
        n = buckets.get(s, 0)
        print(f"  {s}/{G}  {n:6d}  {'#' * int(60 * n / max(1, len(rates)))}")
    exp_inf = sum(informative_prob(r, G) for r in rates) / len(rates)
    kept = sum(0 < r < 1 for r in rates)
    print(f"\npredicted informative-group fraction, unfiltered: {exp_inf:.3f}")
    print(f"prompts kept by the offline filter (0 < p < 1):    {kept} ({kept / len(rates):.1%})")
    filt = [r for r in rates if 0 < r < 1]
    if filt:
        print(f"predicted informative-group fraction, filtered:   {sum(informative_prob(r, G) for r in filt) / len(filt):.3f}")
        print("  (filtered < 1 because a prompt with p = 1/8 still yields an all-fail group often: (7/8)^8 = 0.34)")
    return {"n": len(rates), "informative_unfiltered": exp_inf, "kept": kept}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    f = sub.add_parser("filter")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--data", required=True)
    r.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "profile":
        profile(a)
    elif a.cmd == "filter":
        import pandas as pd

        df = pd.read_parquet(a.data)
        keep = df[(df["pass_rate"] > 0) & (df["pass_rate"] < 1)]
        keep.drop(columns=["pass_rate", "truncated_frac"]).to_parquet(a.out, index=False)
        print(json.dumps({"in": len(df), "kept": len(keep), "out": a.out}))
    else:
        import pandas as pd

        report_df(pd.read_parquet(a.data), a.k)


if __name__ == "__main__":
    main()
