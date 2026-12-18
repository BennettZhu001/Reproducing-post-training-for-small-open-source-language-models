"""Greedy pass@1 on the GSM8K test set.

Used inside training (periodic eval) and standalone:

    python -m nano_grpo.evaluate --model_name Qwen/Qwen2.5-0.5B-Instruct            # baseline
    python -m nano_grpo.evaluate --model_name runs/baseline/final --rollout_backend vllm

Greedy decoding (temperature 0) removes sampling noise, so two evaluations of
the same weights give the same number. Training reward is measured at
temperature 1 and is therefore lower than this accuracy; do not compare them.
"""

from __future__ import annotations

import json

import torch

from .config import Config, parse_config
from .data import Example, build_prompts, load_gsm8k
from .rewards import gsm8k_reward


def evaluate(engine, examples: list[Example], cfg: Config) -> dict:
    batch = engine.generate([ex.prompt for ex in examples], n=1, greedy=True)
    infos = [
        gsm8k_reward(t, ex.gold, cfg.prompt_style, cfg.correct_weight, cfg.format_weight)
        for t, ex in zip(batch.texts, examples)
    ]
    n = len(infos)
    return {
        "eval/accuracy": sum(i.correct for i in infos) / n,
        "eval/format": sum(i.formatted for i in infos) / n,
        "eval/len": batch.lengths().float().mean().item(),
        "eval/truncated": batch.truncated.float().mean().item(),
    }


def main(argv: list[str] | None = None) -> None:
    from .rollout import make_engine
    from .train import load_policy, load_tokenizer

    cfg = parse_config(argv)
    tokenizer = load_tokenizer(cfg.model_name)
    test_set = load_gsm8k("test")
    build_prompts(test_set, tokenizer, cfg.prompt_style, cfg.enable_thinking)
    if cfg.final_eval_samples:
        test_set = test_set[: cfg.final_eval_samples]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = None
    if cfg.rollout_backend == "hf":
        cfg.gradient_checkpointing = False
        policy = load_policy(cfg, device)
    engine = make_engine(cfg, policy, tokenizer)
    result = {"model": cfg.model_name, "n": len(test_set), "prompt_style": cfg.prompt_style, **evaluate(engine, test_set, cfg)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
