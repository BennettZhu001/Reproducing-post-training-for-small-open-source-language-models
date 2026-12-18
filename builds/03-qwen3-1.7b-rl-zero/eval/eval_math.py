"""Evaluate one model on the six math benchmarks with vLLM, outside verl.

Same prompts (the parquet files from data/prepare_data.py), same chat template (the tokenizer's)
and same graders (reward/math_reward.py) as training, so a gap between this script and verl's
validation logs can only come from sampling noise or checkpoint choice.

Default sampling is the reference paper's protocol: 8 samples, temperature 1.0, top-p 0.7,
4096 new tokens. Results go to a JSON file that eval/summarize.py compares with the paper.

Usage (one GPU, e.g. the RTX 4090 48GB):
    CUDA_VISIBLE_DEVICES=2 python eval/eval_math.py --model $MODEL_DIR --tokenizer $MODEL_DIR \
        --data-dir $DATA_DIR --label base --out results/base.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUILD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD_DIR / "reward"))
sys.path.insert(0, str(BUILD_DIR / "eval"))

from math_reward import grade  # noqa: E402  (same graders as training)
from metrics import summarize  # noqa: E402

BENCHMARKS = ["math500", "aime24", "aime25", "amc23", "minerva", "olympiadbench"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF folder: the base model or <ckpt>/actor/huggingface")
    p.add_argument("--tokenizer", default=None, help="defaults to --model; pass the base MODEL_DIR to be safe")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    p.add_argument("--label", required=True, help="name used in the summary table, e.g. base or step42")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument(
        "--grader",
        choices=["math_verify", "lighteval", "union"],
        default="math_verify",
        help="which verdict counts as correct in the headline numbers (both are always reported)",
    )
    p.add_argument("--save-samples", action="store_true", help="also write every response to <out>.samples.jsonl")
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok_path = args.tokenizer or args.model
    tok = AutoTokenizer.from_pretrained(tok_path)
    stop_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")})

    rows = []
    for name in args.benchmarks.split(","):
        df = pd.read_parquet(args.data_dir / "eval" / f"{name}.parquet")
        for _, r in df.iterrows():
            messages = [dict(m) for m in r["prompt"]]
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            rows.append(
                {
                    "benchmark": name,
                    "index": int(r["extra_info"]["index"]),
                    "prompt": text,
                    "ground_truth": r["reward_model"]["ground_truth"],
                }
            )
    max_prompt = max(len(tok(r["prompt"]).input_ids) for r in rows)
    print(f"{len(rows)} problems, longest prompt {max_prompt} tokens, stop ids {stop_ids}")

    llm = LLM(
        model=args.model,
        tokenizer=tok_path,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_prompt + args.max_tokens,
        enable_prefix_caching=True,
    )
    params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_ids,
    )  # no per-request seed: LLM(seed=...) seeds the engine, and n samples must stay independent
    t0 = time.time()
    outputs = llm.generate([r["prompt"] for r in rows], params)
    gen_seconds = time.time() - t0

    samples = []
    for r, out in zip(rows, outputs, strict=True):
        for j, o in enumerate(out.outputs):
            samples.append(
                {
                    "benchmark": r["benchmark"],
                    "index": r["index"],
                    "sample": j,
                    "ground_truth": r["ground_truth"],
                    "text": o.text,
                    "tokens": len(o.token_ids),
                    "finish_reason": o.finish_reason,
                }
            )
    with ThreadPoolExecutor(max_workers=16) as pool:
        verdicts = list(pool.map(lambda s: grade(s["text"], s["ground_truth"]), samples))
    for s, v in zip(samples, verdicts, strict=True):
        s.update(v)
        s["union"] = max(v.values())

    total_tokens = sum(s["tokens"] for s in samples)
    result = {
        "label": args.label,
        "model": args.model,
        "settings": {k: getattr(args, k) for k in ["n", "temperature", "top_p", "max_tokens", "seed", "grader"]},
        "generation": {
            "seconds": round(gen_seconds, 1),
            "tokens": total_tokens,
            "tokens_per_second": round(total_tokens / gen_seconds, 1),
        },
        "benchmarks": {},
    }
    sdf = pd.DataFrame(samples)
    for name, g in sdf.groupby("benchmark", sort=False):
        g = g.sort_values(["index", "sample"])
        matrix = {
            key: g.pivot(index="index", columns="sample", values=key).to_numpy()
            for key in ["lighteval", "math_verify", "union"]
        }
        stats = summarize(matrix[args.grader], seed=args.seed)
        stats["acc_lighteval"] = 100 * float(matrix["lighteval"].mean())
        stats["acc_math_verify"] = 100 * float(matrix["math_verify"].mean())
        stats["grader_disagree"] = 100 * float((matrix["lighteval"] != matrix["math_verify"]).mean())
        stats["mean_response_tokens"] = float(g["tokens"].mean())
        stats["truncated"] = 100 * float((g["finish_reason"] == "length").mean())
        stats["has_boxed"] = 100 * float(g["text"].str.contains("\\boxed", regex=False).mean())
        result["benchmarks"][name] = stats
        n = args.n
        print(
            f"{name:14s} acc@{n} {stats[f'acc@{n}']:6.2f}  pass@{n} {stats[f'pass@{n}']:6.2f}  "
            f"best@{n}(verl) {stats[f'best@{n}_verl']:6.2f}  len {stats['mean_response_tokens']:6.0f}  "
            f"trunc {stats['truncated']:5.1f}%  "
            f"lighteval/math_verify {stats['acc_lighteval']:.1f}/{stats['acc_math_verify']:.1f}"
        )

    bench = result["benchmarks"]
    result["average"] = {
        key: float(np.mean([b[key] for b in bench.values()]))
        for key in [f"acc@{args.n}", f"pass@{args.n}", f"best@{args.n}_verl"]
    }
    print(f"{'average':14s} " + "  ".join(f"{k} {v:.2f}" for k, v in result["average"].items()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    if args.save_samples:
        sdf.to_json(args.out.with_suffix(".samples.jsonl"), orient="records", lines=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
