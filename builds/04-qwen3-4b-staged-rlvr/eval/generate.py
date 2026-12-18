"""Batched sampling with vLLM, used by the eval harness and the pass-rate profiler.

The chat template comes from the model directory. Every model in this build descends from
scripts/prepare_base.py's patched base, so they all carry the same ChatML template and stop tokens.
"""

from __future__ import annotations

import os


def load_llm(model: str, gpu_memory_utilization: float = 0.85, max_model_len: int = 6144, lora: str | None = None, seed: int = 0):
    from vllm import LLM

    kw = dict(
        model=model,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        seed=seed,
        enable_prefix_caching=True,
    )
    if lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    return LLM(**kw)


def render(llm, user_prompts: list[str]) -> list[str]:
    tok = llm.get_tokenizer()
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in user_prompts]


def sample(
    llm,
    user_prompts: list[str],
    n: int,
    temperature: float,
    top_p: float = 1.0,
    max_tokens: int = 4096,
    seed: int = 0,
    lora: str | None = None,
) -> list[list[dict]]:
    """Returns, per prompt, n dicts {text, n_tokens, truncated}."""
    from vllm import SamplingParams

    sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    lora_req = None
    if lora:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("adapter", 1, os.path.abspath(lora))
    outs = llm.generate(render(llm, user_prompts), sp, lora_request=lora_req)
    return [
        [{"text": c.text, "n_tokens": len(c.token_ids), "truncated": c.finish_reason == "length"} for c in o.outputs]
        for o in outs
    ]
