"""Back-of-the-envelope GPU memory budget for a nano-GRPO run.

    python scripts/memory_budget.py                                   # defaults = baseline run
    python scripts/memory_budget.py --micro_batch_size 16 --gradient_checkpointing false
    python scripts/memory_budget.py --model_name Qwen/Qwen3-0.6B --rollout_backend vllm

Every number is derived from the model's shape with the formulas printed next
to it (see docs/02_systems.md §1 for the derivations). They are estimates,
good to roughly +-30%: compare them with `mem/train_peak_gb` in metrics.jsonl
(and with nvidia-smi, which also counts vLLM's pool and the CUDA context).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from nano_grpo.config import Config, parse_config  # noqa: E402

GB = 1e9


@dataclass
class Shape:
    hidden: int  # h
    intermediate: int  # I (SwiGLU inner width)
    layers: int  # L
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int  # V
    tied: bool  # lm_head shares the embedding matrix
    qkv_bias: bool

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    def params(self) -> dict[str, int]:
        h, I = self.hidden, self.intermediate
        attn = h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h
        if self.qkv_bias:
            attn += self.q_dim + 2 * self.kv_dim
        per_layer = attn + 3 * h * I + 2 * h  # + two RMSNorm weight vectors
        return {
            "embedding": self.vocab * h,
            "transformer layers": self.layers * per_layer + h,
            "lm_head (untied)": 0 if self.tied else self.vocab * h,
        }


# Fallback shapes so the script runs offline. Read from config.json when possible.
KNOWN = {
    "Qwen/Qwen2.5-0.5B-Instruct": Shape(896, 4864, 24, 14, 2, 64, 151936, True, True),
    "Qwen/Qwen3-0.6B": Shape(1024, 3072, 28, 16, 8, 128, 151936, True, False),
}


def load_shape(name: str) -> Shape:
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(name)
        return Shape(
            c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads,
            getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads, c.vocab_size,
            bool(c.tie_word_embeddings), "qwen2" in c.model_type,
        )
    except Exception as e:  # offline, gated, ...
        if name in KNOWN:
            return KNOWN[name]
        raise SystemExit(f"cannot read config for {name}: {e}")


def activation_bytes_per_token_per_layer(s: Shape) -> int:
    """Tensors autograd keeps for backward, per token, one decoder layer, bf16 autocast + fp32 residual.

    attention block: RMSNorm (fp32 in + fp32 normalized = 8h) + bf16 copy fed to q/k/v (2h)
                     + q, rotated q, attention output (3 * 2*q_dim) + k, v, rotated k (3 * 2*kv_dim)
    MLP block:       RMSNorm (8h) + bf16 input to gate/up (2h)
                     + gate, up, silu(gate), silu(gate)*up (4 * 2*I)
    (flash / memory-efficient attention never stores the s x s score matrix)
    """
    attn = 8 * s.hidden + 2 * s.hidden + 6 * s.q_dim + 6 * s.kv_dim
    mlp = 8 * s.hidden + 2 * s.hidden + 8 * s.intermediate
    return attn + mlp


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpu_gb", type=float, default=32.0, help="RTX 5090 = 32, RTX 4090 48GB mod = 48")
    known, rest = ap.parse_known_args()
    cfg: Config = parse_config(rest)
    s = load_shape(cfg.model_name)
    P = sum(s.params().values())
    T_mb = cfg.micro_batch_size * (cfg.max_prompt_tokens + cfg.max_new_tokens)  # tokens in one micro-batch
    C_mb = cfg.micro_batch_size * cfg.max_new_tokens  # completion tokens (logits are only computed for these)
    a_layer = activation_bytes_per_token_per_layer(s)

    rows: list[tuple[str, float, str]] = []

    def add(name, nbytes, formula):
        rows.append((name, nbytes / GB, formula))

    print(f"\n{cfg.model_name}: {P / 1e6:.1f}M parameters")
    for k, v in s.params().items():
        if v:
            print(f"  {k:<20s} {v / 1e6:8.1f}M  ({100 * v / P:.0f}%)")

    print("\n-- persistent training state --")
    add("fp32 master weights", 4 * P, "4 B x params")
    add("fp32 gradients", 4 * P, "4 B x params")
    add("Adam m and v (fp32)", 8 * P, "2 x 4 B x params")
    add("bf16 weight copies (autocast cache)", 2 * P, "2 B x params, during fwd/bwd only")
    if cfg.beta > 0:
        add("reference model (bf16)", 2 * P, "2 B x params")
    state = sum(r[1] for r in rows)

    print_rows(rows)
    rows.clear()
    print(f"\n-- one micro-batch: {cfg.micro_batch_size} seqs x {cfg.max_prompt_tokens}+{cfg.max_new_tokens} tokens --")
    if cfg.gradient_checkpointing:
        add("layer-boundary checkpoints", s.layers * T_mb * s.hidden * 4, "L x tokens x h x 4 B (fp32 residual)")
        add("one layer recomputed in backward", T_mb * a_layer, f"tokens x {a_layer / 1e3:.0f} KB")
    else:
        add("all layer activations", s.layers * T_mb * a_layer, f"L x tokens x {a_layer / 1e3:.0f} KB")
    add("logits bf16 + fp32 copy", C_mb * s.vocab * 6, "completion tokens x V x (2 + 4) B")
    add("logits gradient (backward)", C_mb * s.vocab * 4, "completion tokens x V x 4 B")
    act = sum(r[1] for r in rows)
    print_rows(rows)
    rows.clear()

    print(f"\n-- generation: {cfg.rollouts_per_step} sequences --")
    kv_per_token = 2 * s.layers * s.kv_dim * 2
    if cfg.rollout_backend == "hf":
        n_seq = min(cfg.gen_batch_size, cfg.rollouts_per_step)
        add("KV cache (HF, bf16)", n_seq * (cfg.max_prompt_tokens + cfg.max_new_tokens) * kv_per_token,
            f"seqs x tokens x 2(K,V) x L x kv_dim x 2 B = {kv_per_token / 1e3:.1f} KB/token")
        gen = sum(r[1] for r in rows)
        vllm = 0.0
    else:
        vllm = cfg.vllm_gpu_memory_utilization * known.gpu_gb
        add("vLLM pool (weights + KV + graphs)", vllm * GB, f"{cfg.vllm_gpu_memory_utilization} x {known.gpu_gb:.0f} GB")
        add("  of which bf16 weights", 2 * P, "2 B x params")
        gen = 0.0
    print_rows(rows)

    peak = state + max(act, gen) + vllm
    print(f"\nestimated peak = state {state:.1f} + max(train {act:.1f}, HF gen {gen:.1f}) + vLLM {vllm:.1f}"
          f" = {peak:.1f} GB of {known.gpu_gb:.0f} GB  (+ ~0.5-1 GB CUDA context, + allocator fragmentation)")
    print(f"KV cache needed for one rollout batch: {cfg.rollouts_per_step * (cfg.max_prompt_tokens + cfg.max_new_tokens) * kv_per_token / GB:.2f} GB")


def print_rows(rows):
    for name, gb, formula in rows:
        print(f"  {name:<36s} {gb:6.2f} GB   {formula}")


if __name__ == "__main__":
    main()
