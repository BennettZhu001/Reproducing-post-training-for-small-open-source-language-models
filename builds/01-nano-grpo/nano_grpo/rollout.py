"""Rollout engines: turn prompts into sampled completions.

Two interchangeable backends with the same interface:

    engine.generate(prompts, n, greedy=False) -> RolloutBatch
    engine.sync_weights(policy)                # push new weights after each update

* HFEngine uses `model.generate` on the *training* model itself. Simple, no
  second copy of the weights, no weight sync, sampler == trainer numerically.
  Slow: Python overhead per decode step, padding waste, no paged KV cache.
* VLLMEngine runs vLLM inside this same Python process, on the same GPU, with
  its own bf16 copy of the weights. 3-10x faster generation, but the weights
  must be copied in after every optimizer step, and its kernels produce
  slightly different log-probs than the trainer (we log that mismatch).

See docs/02_systems.md for why generation dominates RL wall-clock time.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass

import torch

from .config import Config


@dataclass
class RolloutBatch:
    """N = num_prompts * n sequences, ordered group by group:
    rows [0, n) answer prompt 0, rows [n, 2n) answer prompt 1, ...

    Layout of one row (P = longest prompt, C = longest completion):

        prompt_ids      [pad pad p p p p]    left-padded  (so every prompt ends at column P-1)
        completion_ids  [c c c EOS pad pad]  right-padded (so every completion starts at column 0)

    Left/right padding makes `cat(prompt_ids, completion_ids)` a valid batch in
    which completion token t of every row sits at the same column P + t.
    """

    prompt_ids: torch.Tensor  # [N, P] long
    prompt_mask: torch.Tensor  # [N, P] long, 1 = real token
    completion_ids: torch.Tensor  # [N, C] long
    completion_mask: torch.Tensor  # [N, C] long, 1 = real token (EOS included, padding excluded)
    truncated: torch.Tensor  # [N] bool, True = hit max_new_tokens without emitting EOS
    texts: list[str]  # decoded completions (special tokens stripped)
    sampler_logprobs: torch.Tensor | None = None  # [N, C] log-probs reported by vLLM's sampler

    @property
    def size(self) -> int:
        return self.prompt_ids.shape[0]

    def lengths(self) -> torch.Tensor:
        return self.completion_mask.sum(-1)

    @staticmethod
    def from_lists(prompts, completions, truncated, tokenizer, sampler_logprobs=None) -> "RolloutBatch":
        pad = tokenizer.pad_token_id
        N, P = len(prompts), max(len(p) for p in prompts)
        C = max(1, max(len(c) for c in completions))
        prompt_ids = torch.full((N, P), pad, dtype=torch.long)
        prompt_mask = torch.zeros((N, P), dtype=torch.long)
        completion_ids = torch.full((N, C), pad, dtype=torch.long)
        completion_mask = torch.zeros((N, C), dtype=torch.long)
        lp = torch.zeros((N, C)) if sampler_logprobs is not None else None
        for i, (p, c) in enumerate(zip(prompts, completions)):
            prompt_ids[i, P - len(p) :] = torch.tensor(p)
            prompt_mask[i, P - len(p) :] = 1
            if c:
                completion_ids[i, : len(c)] = torch.tensor(c)
                completion_mask[i, : len(c)] = 1
                if lp is not None:
                    lp[i, : len(c)] = torch.tensor(sampler_logprobs[i])
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        return RolloutBatch(prompt_ids, prompt_mask, completion_ids, completion_mask, torch.tensor(truncated), texts, lp)


def eos_token_ids(tokenizer, model_name_or_path: str | None = None) -> list[int]:
    """All token ids that end an assistant turn.

    Qwen2.5-Instruct ends turns with <|im_end|> but its generation_config also
    lists <|endoftext|>. Missing one of them means some completions never "end"
    and get truncated at max_new_tokens.
    """
    ids = {tokenizer.eos_token_id}
    if model_name_or_path is not None:
        try:
            from transformers import GenerationConfig

            gc_eos = GenerationConfig.from_pretrained(model_name_or_path).eos_token_id
            ids |= set(gc_eos if isinstance(gc_eos, list) else [gc_eos])
        except (OSError, ValueError):
            pass  # no generation_config.json: tokenizer EOS only
    return sorted(i for i in ids if i is not None)


def cut_at_eos(ids: list[int], eos: set[int]) -> tuple[list[int], bool]:
    """Keep tokens up to and including the first EOS. Returns (ids, truncated)."""
    for t, tok in enumerate(ids):
        if tok in eos:
            return ids[: t + 1], False
    return ids, True


# --------------------------------------------------------------------------- #
# Backend 1: plain transformers                                                #
# --------------------------------------------------------------------------- #


def make_generation_config(cfg: Config, eos: list[int], pad: int, greedy: bool):
    """A GenerationConfig in which EVERY sampling knob is set explicitly.

    transformers fills any knob we leave as None from the model's own
    generation_config.json, and Qwen2.5-Instruct ships temperature=0.7,
    top_p=0.8, top_k=20, repetition_penalty=1.05. Silently sampling from that
    distorted distribution while computing log-probs of the plain softmax
    would make every "on-policy" update slightly off-policy.
    tests/test_rollout.py checks the sampler's scores equal logits / T.
    """
    from transformers import GenerationConfig

    common = dict(
        max_new_tokens=cfg.max_new_tokens,
        eos_token_id=eos,
        pad_token_id=pad,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        typical_p=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
    )
    if greedy:
        return GenerationConfig(do_sample=False, temperature=1.0, **common)
    return GenerationConfig(do_sample=True, temperature=cfg.temperature, **common)


class HFEngine:
    def __init__(self, model, tokenizer, cfg: Config):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        self.eos = eos_token_ids(tokenizer, getattr(model, "name_or_path", None))

    @torch.no_grad()
    def generate(self, prompts: list[str], n: int, greedy: bool = False) -> RolloutBatch:
        tok, model, cfg = self.tokenizer, self.model, self.cfg
        prompt_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
        expanded = [ids for ids in prompt_ids for _ in range(n)]
        gen_cfg = make_generation_config(cfg, self.eos, tok.pad_token_id, greedy)
        device = next(model.parameters()).device
        eos_set = set(self.eos)

        was_training = model.training
        model.eval()  # also turns gradient checkpointing off, which is incompatible with the KV cache
        out_completions, out_truncated = [], []
        for start in range(0, len(expanded), cfg.gen_batch_size):
            chunk = expanded[start : start + cfg.gen_batch_size]
            P = max(len(x) for x in chunk)
            input_ids = torch.tensor([[tok.pad_token_id] * (P - len(x)) + x for x in chunk], device=device)
            attention_mask = torch.tensor([[0] * (P - len(x)) + [1] * len(x) for x in chunk], device=device)
            with autocast(device):
                out = model.generate(input_ids=input_ids, attention_mask=attention_mask, generation_config=gen_cfg)
            for row in out[:, P:].tolist():
                ids, trunc = cut_at_eos(row, eos_set)
                out_completions.append(ids)
                out_truncated.append(trunc)
        model.train(was_training)
        return RolloutBatch.from_lists(expanded, out_completions, out_truncated, tok)

    def sync_weights(self, policy) -> None:
        pass  # generation already uses the training weights


def autocast(device):
    """bf16 autocast on GPU; a no-op context on CPU (tests run in fp32 there)."""
    if isinstance(device, torch.device):
        device = device.type
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda"))


# --------------------------------------------------------------------------- #
# Backend 2: vLLM, colocated in this process                                  #
# --------------------------------------------------------------------------- #


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class VLLMEngine:
    """vLLM living inside the trainer process, on the same GPU.

    This mirrors TRL's GRPO "colocate" mode (trl 1.20 with vLLM 0.35):
      * VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps vLLM's engine core in this
        process instead of a child process, so its nn.Module is reachable as a
        Python object and weights can be copied GPU-to-GPU without pickling.
      * distributed_executor_backend="external_launcher" tells vLLM that we (not
        vLLM) own the process; it reads RANK/WORLD_SIZE from the environment.
      * gpu_memory_utilization caps vLLM's slice of the GPU (weights + KV cache
        + CUDA graphs). The trainer gets what is left.
    """

    def __init__(self, cfg: Config, tokenizer):
        for k, v in {
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
            "MASTER_ADDR": "localhost",
        }.items():
            os.environ.setdefault(k, v)
        os.environ.setdefault("MASTER_PORT", str(_free_port()))
        from vllm import LLM

        self.cfg, self.tokenizer = cfg, tokenizer
        self.eos = set(eos_token_ids(tokenizer, cfg.model_name))
        max_len = cfg.max_prompt_tokens + cfg.max_new_tokens
        self.llm = LLM(
            model=cfg.model_name,
            dtype="bfloat16",
            gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
            max_model_len=max_len,
            max_num_batched_tokens=max(4096, max_len),
            distributed_executor_backend="external_launcher",
            seed=cfg.seed,
            enable_prefix_caching=True,  # the G samples of one prompt share its KV cache
            enforce_eager=cfg.vllm_enforce_eager,
            generation_config="vllm",  # ignore the model's generation_config.json sampling defaults
            # vLLM >= 0.34 can size its KV cache to all memory free after warmup; we share the GPU, so no.
            enable_extensible_kv_cache=False,
        )

    def generate(self, prompts: list[str], n: int, greedy: bool = False) -> RolloutBatch:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        cfg = self.cfg
        prompt_ids = [self.tokenizer(p, add_special_tokens=False).input_ids for p in prompts]
        params = SamplingParams(
            n=n,
            temperature=0.0 if greedy else cfg.temperature,
            top_p=1.0 if greedy else cfg.top_p,
            top_k=0,
            repetition_penalty=1.0,
            max_tokens=cfg.max_new_tokens,
            logprobs=0,  # also return the log-prob of each sampled token
        )
        outputs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids], params, use_tqdm=False)
        P, C, T, L = [], [], [], []
        for ids, out in zip(prompt_ids, outputs):
            for o in out.outputs:  # the n samples of this prompt
                comp, trunc = cut_at_eos(list(o.token_ids), self.eos)
                P.append(ids)
                C.append(comp)
                T.append(trunc)
                L.append([d[t].logprob for d, t in zip(o.logprobs, comp)])
        return RolloutBatch.from_lists(P, C, T, self.tokenizer, sampler_logprobs=L)

    @torch.no_grad()
    def sync_weights(self, policy) -> None:
        """Copy the trainer's fp32 master weights into vLLM's bf16 copy.

        Parameter by parameter, so the only extra memory is one bf16 tensor.
        Names are Hugging Face names; vLLM maps them (and fuses q/k/v, gate/up)
        inside load_weights. Afterwards the prefix cache must be dropped: its
        KV entries were computed by the old weights.
        """
        model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        for name, p in policy.named_parameters():
            model.load_weights([(name, p.detach().to(torch.bfloat16))])
        self.llm.reset_prefix_cache()


def make_engine(cfg: Config, policy, tokenizer):
    if cfg.rollout_backend == "vllm":
        return VLLMEngine(cfg, tokenizer)
    return HFEngine(policy, tokenizer, cfg)
