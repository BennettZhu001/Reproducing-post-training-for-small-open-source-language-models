"""All knobs of a run live in one dataclass.

Every field is also a command-line flag, e.g. ``--group_size 16 --beta 0.04``.
The defaults are the "baseline" run described in docs/03_running.md.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass


@dataclass
class Config:
    # ----- model ---------------------------------------------------------------
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # Passed to the chat template. Only Qwen3 reads it; other templates ignore it.
    enable_thinking: bool = False

    # ----- data / prompt -------------------------------------------------------
    # "boxed": "Please reason step by step ... \boxed{}" (Qwen's own math prompt).
    #          Qwen2.5-0.5B-Instruct already answers in this format most of the time.
    # "xml":   <reasoning>...</reasoning><answer>...</answer>, the prompt of the widely
    #          copied GRPO GSM8K demo. Qwen2.5-0.5B-Instruct never produced the tags
    #          in our check (0 of 64 samples at T=1), so every group has zero reward
    #          variance and GRPO gets no gradient. Kept as a lesson; see docs/04.
    prompt_style: str = "boxed"
    max_prompt_tokens: int = 256  # prompts longer than this are dropped

    # ----- rollout (generation) ------------------------------------------------
    rollout_backend: str = "hf"  # "hf" (plain transformers .generate) or "vllm"
    prompts_per_step: int = 16  # B: distinct questions per training step
    group_size: int = 8  # G: samples per question (the "group" in GRPO)
    max_new_tokens: int = 512
    temperature: float = 1.0  # sampling temperature; the policy we train is softmax(logits / T)
    top_p: float = 1.0  # keep 1.0 so the sampler matches the policy exactly (see docs/02_systems.md)
    gen_batch_size: int = 128  # max sequences per .generate call (HF backend / eval)
    vllm_gpu_memory_utilization: float = 0.30  # fraction of the GPU that vLLM may take
    vllm_enforce_eager: bool = False  # True skips CUDA-graph capture (slower decode, faster start)

    # ----- reward --------------------------------------------------------------
    correct_weight: float = 1.0
    format_weight: float = 0.1  # bonus for a well-formed answer, independent of correctness

    # ----- GRPO objective ------------------------------------------------------
    # How per-token losses are averaged into one number. They differ only by a
    # per-sequence weight w_i (see grpo.sequence_weights and docs/01_algorithm.md):
    #   "seq"      original GRPO: mean over tokens, then mean over sequences
    #   "token"    DAPO: one mean over all tokens in the batch (TRL's default)
    #   "constant" Dr. GRPO: sum over tokens / (num_sequences * max_new_tokens)
    loss_agg: str = "token"
    adv_std_norm: bool = True  # divide advantages by the group std (Dr. GRPO sets False)
    clip_eps_low: float = 0.2  # PPO clip range is [1 - low, 1 + high]
    clip_eps_high: float = 0.2  # DAPO "clip-higher" uses 0.28
    beta: float = 0.0  # KL(pi || pi_ref) coefficient; DeepSeekMath used 0.04
    ppo_epochs: int = 1  # mu in the GRPO paper: passes over each rollout batch
    minibatches: int = 1  # optimizer steps per pass; 1 + ppo_epochs=1 means strictly on-policy
    micro_batch_size: int = 8  # sequences per forward/backward (memory knob only, no effect on math)

    # ----- optimization --------------------------------------------------------
    lr: float = 2e-6
    warmup_steps: int = 10
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True

    # ----- schedule / bookkeeping -----------------------------------------------
    num_steps: int = 300
    eval_every: int = 50  # 0 disables periodic eval
    eval_samples: int = 500  # GSM8K test questions per periodic eval; 0 = all 1319
    final_eval_samples: int = 0  # 0 = all 1319
    save_every: int = 0  # 0 = only save at the end
    log_samples_every: int = 10  # dump a few completions to samples.jsonl
    seed: int = 0
    output_dir: str = "runs/baseline"
    wandb_project: str = ""  # empty = no Weights & Biases logging

    @property
    def rollouts_per_step(self) -> int:
        return self.prompts_per_step * self.group_size

    def validate(self) -> None:
        assert self.rollout_backend in ("hf", "vllm"), self.rollout_backend
        assert self.prompt_style in ("xml", "boxed"), self.prompt_style
        assert self.loss_agg in ("seq", "token", "constant"), self.loss_agg
        assert self.group_size >= 2, "GRPO needs at least 2 samples per group to form a baseline"
        assert self.rollouts_per_step % self.minibatches == 0, "minibatches must divide B*G"


def _str2bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y"):
        return True
    if s.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {s!r}")


def parse_config(argv: list[str] | None = None, base: Config | None = None) -> Config:
    """Build a Config from command-line flags. Every dataclass field is a flag."""
    base = base or Config()
    parser = argparse.ArgumentParser(description="nano GRPO")
    for f in dataclasses.fields(Config):
        default = getattr(base, f.name)
        kind = type(default)
        parser.add_argument(
            f"--{f.name}",
            type=_str2bool if kind is bool else kind,
            default=default,
            help=f"(default: {default})",
        )
    cfg = Config(**vars(parser.parse_args(argv)))
    cfg.validate()
    return cfg
