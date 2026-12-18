"""Memory and throughput budget for multi-turn agent RL with LoRA on home GPUs.

The setup this models is verl's colocated "hybrid engine": the same GPUs
alternate between two phases.

  Phase R (rollout)  vLLM is awake. The FSDP training state is offloaded to
                     host RAM (param_offload / optimizer_offload), so the GPU
                     holds vLLM weights + LoRA adapter + KV cache.
  Phase T (training) vLLM sleeps (weights to host, KV freed). The GPU holds
                     the FSDP shards, one or two gathered layers, LoRA
                     optimizer state, checkpointed activations and logits.

Every term below is a separate function so you can see what each component
costs on its own (see `isolate_knobs`). All numbers are estimates from first
principles. Replace the overhead constants with measurements from your own
fit matrix (`torch.cuda.max_memory_allocated`, vLLM's startup log line
"GPU KV cache size: N tokens") as soon as you have them.

Run:  python -m ctxmgmt.budget --help
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

GiB = float(2**30)
KiB = 1024.0


# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_gib: float  # what torch reports as total memory
    mem_bw_gbs: float  # spec-sheet memory bandwidth, GB/s
    bf16_tflops: float  # dense BF16 tensor throughput with FP32 accumulate
    pcie_gbs: float  # effective host<->device bandwidth, one direction


GPUS: dict[str, GPUSpec] = {
    # RTX 5090: 32 GB GDDR7, 1792 GB/s, PCIe 5.0 x16, sm_120 (Blackwell).
    "rtx5090": GPUSpec("RTX 5090 32GB", 31.84, 1792.0, 209.5, 50.0),
    # RTX 4090 with 48 GB (modded board): same Ada die as the 24 GB card.
    "rtx4090-48g": GPUSpec("RTX 4090 48GB", 47.99, 1008.0, 165.2, 25.0),
    # For cluster planning (Paper 3 at 32B).
    "h100-sxm": GPUSpec("H100 SXM 80GB", 79.10, 3350.0, 989.0, 50.0),
}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    hidden: int
    intermediate: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    tied_embeddings: bool
    # Hybrid linear attention (Qwen3.5 / Qwen3-Next). 0 means a dense model.
    n_linear_layers: int = 0
    lin_qk_heads: int = 0
    lin_v_heads: int = 0
    lin_head_dim: int = 0
    gated_q: bool = False  # q_proj also emits an output gate (Qwen3.5 attention)
    frozen_extra_params: float = 0.0  # vision tower, MTP head: loaded, never trained
    note: str = ""

    # ---- structure ------------------------------------------------------
    @property
    def n_attn_layers(self) -> int:
        return self.n_layers - self.n_linear_layers

    def linear_modules(self) -> list[tuple[str, str, int, int, int]]:
        """(name, group, in_features, out_features, number_of_layers)."""
        h, inter = self.hidden, self.intermediate
        a, n = self.n_attn_layers, self.n_layers
        q_out = self.n_heads * self.head_dim * (2 if self.gated_q else 1)
        kv_out = self.n_kv_heads * self.head_dim
        mods = [
            ("q_proj", "attn", h, q_out, a),
            ("k_proj", "attn", h, kv_out, a),
            ("v_proj", "attn", h, kv_out, a),
            ("o_proj", "attn", self.n_heads * self.head_dim, h, a),
            ("gate_proj", "mlp", h, inter, n),
            ("up_proj", "mlp", h, inter, n),
            ("down_proj", "mlp", inter, h, n),
        ]
        if self.n_linear_layers:
            d, lin = self.lin_head_dim, self.n_linear_layers
            qkvz = 2 * self.lin_qk_heads * d + 2 * self.lin_v_heads * d
            mods += [
                ("in_proj_qkvz", "attn", h, qkvz, lin),
                ("in_proj_ba", "attn", h, 2 * self.lin_v_heads, lin),
                ("out_proj", "attn", self.lin_v_heads * d, h, lin),
            ]
        return mods

    def decoder_params(self) -> float:
        return float(sum(i * o * k for _, _, i, o, k in self.linear_modules()))

    def embedding_params(self) -> float:
        """Input embedding + LM head (one matrix if tied)."""
        return float(self.vocab * self.hidden * (1 if self.tied_embeddings else 2))

    def lm_head_params(self) -> float:
        return float(self.vocab * self.hidden)

    def total_params(self) -> float:
        return self.decoder_params() + self.embedding_params() + self.frozen_extra_params

    def matmul_params(self) -> float:
        """Parameters that take part in a matmul per token (embedding lookup does not)."""
        return self.decoder_params() + self.lm_head_params()

    def avg_layer_params(self) -> float:
        return self.decoder_params() / self.n_layers

    def lora_params(self, rank: int, targets: str = "all-linear") -> float:
        groups = {"all-linear": {"attn", "mlp"}, "attn": {"attn"}, "mlp": {"mlp"}}[targets]
        return float(sum(rank * (i + o) * k for _, g, i, o, k in self.linear_modules() if g in groups))

    # ---- inference state ------------------------------------------------
    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> float:
        """K and V for every full-attention layer, whole model."""
        return 2.0 * self.n_attn_layers * self.n_kv_heads * self.head_dim * dtype_bytes

    def kv_bytes_per_token_per_gpu(self, tp: int, dtype_bytes: int = 2) -> float:
        """vLLM splits KV heads across TP ranks; if TP > n_kv_heads, heads are replicated."""
        heads_per_gpu = math.ceil(self.n_kv_heads / tp) if self.n_kv_heads >= tp else 1
        return 2.0 * self.n_attn_layers * heads_per_gpu * self.head_dim * dtype_bytes

    def linear_state_bytes_per_seq(self, state_bytes: int = 4) -> float:
        """Recurrent state of the linear-attention layers: a d_k x d_v matrix per value head.

        Constant in sequence length, which is the whole point of hybrid models.
        Conv states are a few hundred KB and ignored.
        """
        d = self.lin_head_dim
        return float(self.n_linear_layers * self.lin_v_heads * d * d * state_bytes)

    # ---- training activations ------------------------------------------
    def layer_activation_bytes_per_token(self) -> float:
        """bf16 tensors one decoder layer saves for backward (q/k/v, attention output,
        norms, residuals, gate/up/act/product of the SwiGLU MLP). An estimate."""
        h, inter = self.hidden, self.intermediate
        q_out = self.n_heads * self.head_dim * (2 if self.gated_q else 1)
        kv_out = self.n_kv_heads * self.head_dim
        elems = 4 * h + q_out + 2 * kv_out + self.n_heads * self.head_dim + 4 * inter
        return 2.0 * elems


def _qwen3(name, layers, hidden, inter, heads, kv, vocab=151936, tied=False, note=""):
    return ModelSpec(name, layers, hidden, inter, heads, kv, 128, vocab, tied, note=note)


MODELS: dict[str, ModelSpec] = {
    "qwen2.5-1.5b": ModelSpec("Qwen2.5-1.5B-Instruct", 28, 1536, 8960, 12, 2, 128, 151936, True,
                              note="GiGPO's 1.5B model; continual pilot"),
    "qwen3-1.7b": _qwen3("Qwen3-1.7B", 28, 2048, 6144, 16, 8, tied=True),
    "qwen3-4b": _qwen3("Qwen3-4B", 36, 2560, 9728, 32, 8, tied=True),
    "qwen3-8b": _qwen3("Qwen3-8B", 36, 4096, 12288, 32, 8, note="Thread 6 default"),
    "qwen3-14b": _qwen3("Qwen3-14B", 40, 5120, 17408, 40, 8),
    "qwen3-32b": _qwen3("Qwen3-32B", 64, 5120, 25600, 64, 8, note="cluster only"),
    # Qwen3.5-9B (model card): 32 layers = 8 x (3 Gated DeltaNet + 1 gated attention).
    # Gated attention: 16 Q heads, 4 KV heads, head dim 256. DeltaNet: 16 QK heads,
    # 32 V heads, head dim 128. Vision tower + MTP head approximated as 0.6B frozen params.
    "qwen3.5-9b": ModelSpec("Qwen3.5-9B", 32, 4096, 12288, 16, 4, 256, 248320, False,
                            n_linear_layers=24, lin_qk_heads=16, lin_v_heads=32, lin_head_dim=128,
                            gated_q=True, frozen_extra_params=0.6e9,
                            note="hybrid attention; extras approximate"),
}


def model_from_hf_config(path: str | Path, name: str | None = None) -> ModelSpec:
    """Build a ModelSpec from a Hugging Face config.json (dense Qwen/Llama or Qwen3.5 hybrid)."""
    cfg = json.loads(Path(path).read_text())
    cfg = cfg.get("text_config", cfg)  # multimodal configs nest the LM config
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    n_layers = cfg["num_hidden_layers"]
    n_linear = 0
    if "layer_types" in cfg:
        n_linear = sum(1 for t in cfg["layer_types"] if t != "full_attention")
    elif cfg.get("full_attention_interval"):
        n_linear = n_layers - n_layers // cfg["full_attention_interval"]
    return ModelSpec(
        name=name or cfg.get("_name_or_path", Path(path).parent.name),
        n_layers=n_layers,
        hidden=cfg["hidden_size"],
        intermediate=cfg["intermediate_size"],
        n_heads=heads,
        n_kv_heads=cfg.get("num_key_value_heads", heads),
        head_dim=head_dim,
        vocab=cfg["vocab_size"],
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        n_linear_layers=n_linear,
        lin_qk_heads=cfg.get("linear_num_key_heads", 0) if n_linear else 0,
        lin_v_heads=cfg.get("linear_num_value_heads", 0) if n_linear else 0,
        lin_head_dim=cfg.get("linear_key_head_dim", 0) if n_linear else 0,
        gated_q=bool(cfg.get("attn_output_gate", False)),
    )


# --------------------------------------------------------------------------
# Run configuration (every knob that moves memory or time)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    # LoRA
    lora_rank: int = 32
    lora_targets: str = "all-linear"
    base_weight_bytes: int = 2  # 2 = bf16 base (fsdp_config.model_dtype=bfloat16); 4 = fp32
    trainable_bytes_per_param: int = 16  # fp32 master 4 + fp32 grad 4 + Adam m,v 8
    # Training parallelism (FSDP world size, Ulysses sequence parallel)
    n_train_gpus: int = 2
    sp: int = 1
    # Training micro-batch: ppo_max_token_len_per_gpu with dynamic batch size
    max_token_len_per_gpu: int = 16384
    grad_checkpointing: bool = True
    fused_logprob: bool = True  # verl model.use_fused_kernels: no full [T, V] logits
    logprob_chunk_tokens: int = 2048
    train_overhead_gib: float = 1.5  # CUDA context + NCCL buffers + allocator slack
    param_offload: bool = True  # FSDP state to host RAM while vLLM runs
    optimizer_offload: bool = True
    use_shm: bool = False  # verl model.use_shm: extra copy of the weights in /dev/shm
    # Rollout (vLLM)
    tp: int = 2
    n_rollout_gpus: int = 2
    gpu_memory_utilization: float = 0.80
    vllm_overhead_gib: float = 1.5  # CUDA context + CUDA graphs + sampler workspace
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 128
    kv_dtype_bytes: int = 2
    linear_state_bytes: int = 4
    lora_in_vllm: bool = True  # False = merge LoRA into the base weights before each sync
    # Context
    context_budget: int = 16384  # max live tokens per context segment
    avg_live_frac: float = 0.55  # mean live context / budget, over a rollout's lifetime
    # Workload per training step (for time estimates)
    prompts_per_step: int = 8
    n_per_prompt: int = 8
    gen_tokens_per_traj: int = 3000  # tokens the policy writes (all segments)
    obs_tokens_per_traj: int = 12000  # tool output tokens that must be prefilled
    train_tokens_per_traj: int = 14000  # sum of segment lengths the trainer sees
    use_kl: bool = False  # a reference pass costs one more forward
    # Efficiency assumptions (replace with measurements)
    mfu_train: float = 0.35
    mfu_prefill: float = 0.45
    bw_eff: float = 0.70
    tp_allreduce_us: float = 40.0  # GeForce cards: no NVLink, P2P often off -> slow collectives
    tail_factor: float = 1.5  # the slowest trajectory sets the rollout time


# --------------------------------------------------------------------------
# Phase T: training memory per GPU
# --------------------------------------------------------------------------


def training_memory(m: ModelSpec, c: RunConfig) -> dict[str, float]:
    """Bytes per GPU at the training peak (backward of one micro-batch)."""
    n = c.n_train_gpus
    t = c.max_token_len_per_gpu / c.sp  # tokens per GPU after sequence parallel
    out: dict[str, float] = {}
    # Sharded storage of the frozen base (FSDP flat params), in its storage dtype.
    out["base_shard"] = m.total_params() * c.base_weight_bytes / n
    # Unsharded bf16 working copies: the root unit (embedding + LM head) stays gathered
    # for the whole forward/backward; one layer computes while the next is prefetched.
    out["gathered_root"] = m.embedding_params() * 2 * (1 - 1 / n)
    out["gathered_layers"] = 2 * m.avg_layer_params() * 2 * (1 - 1 / n)
    # LoRA: master weights + grads + Adam, sharded.
    out["lora_state"] = m.lora_params(c.lora_rank, c.lora_targets) * c.trainable_bytes_per_param / n
    # Activations.
    per_layer = m.layer_activation_bytes_per_token()
    if c.grad_checkpointing:
        out["activations_saved"] = t * m.n_layers * m.hidden * 2  # one bf16 hidden state per layer
        out["activations_recompute"] = t * per_layer * 2  # one layer's tensors + their grads
    else:
        out["activations_saved"] = t * m.n_layers * per_layer
        out["activations_recompute"] = 0.0
    # Logits: bf16 logits + fp32 log-softmax + fp32 grad, per token per vocab entry.
    logit_tokens = min(t, c.logprob_chunk_tokens) if c.fused_logprob else t
    out["logits"] = logit_tokens * m.vocab * 10
    out["overhead"] = c.train_overhead_gib * GiB
    out["total"] = sum(out.values())
    return out


# --------------------------------------------------------------------------
# Phase R: rollout memory and KV capacity per GPU
# --------------------------------------------------------------------------


def rollout_memory(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> dict[str, float]:
    out: dict[str, float] = {}
    budget = c.gpu_memory_utilization * gpu.vram_gib * GiB
    out["vllm_budget"] = budget
    out["weights"] = (m.decoder_params() + m.embedding_params() + m.frozen_extra_params) * 2 / c.tp
    out["lora_adapter"] = m.lora_params(c.lora_rank, c.lora_targets) * 2 if c.lora_in_vllm else 0.0
    # Peak activation during vLLM's profiling run (one max_num_batched_tokens forward).
    out["activations"] = c.max_num_batched_tokens * (2 * m.intermediate + 4 * m.hidden) * 2 / c.tp
    out["overhead"] = c.vllm_overhead_gib * GiB
    out["kv_pool"] = budget - out["weights"] - out["lora_adapter"] - out["activations"] - out["overhead"]
    # What the training process keeps on the GPU while vLLM runs (outside vLLM's budget).
    resident = 0.5 * GiB  # its CUDA context
    if not c.param_offload:
        resident += m.total_params() * c.base_weight_bytes / c.n_train_gpus
    if not c.optimizer_offload:
        resident += m.lora_params(c.lora_rank, c.lora_targets) * c.trainable_bytes_per_param / c.n_train_gpus
    out["train_resident"] = resident
    out["headroom_outside_vllm"] = (1 - c.gpu_memory_utilization) * gpu.vram_gib * GiB - resident
    return out


def kv_capacity(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> dict[str, float]:
    r = rollout_memory(m, c, gpu)
    kv_tok = m.kv_bytes_per_token_per_gpu(c.tp, c.kv_dtype_bytes)
    state = m.linear_state_bytes_per_seq(c.linear_state_bytes) / c.tp
    pool = max(r["kv_pool"], 0.0)
    full = c.context_budget * kv_tok + state
    avg = c.avg_live_frac * c.context_budget * kv_tok + state
    return {
        "kv_bytes_per_token_per_gpu": kv_tok,
        "state_bytes_per_seq_per_gpu": state,
        "kv_pool_bytes": pool,
        "capacity_tokens": pool / kv_tok,
        "seqs_at_full_budget": pool / full,
        "seqs_at_avg_context": pool / avg,
        "bytes_per_seq_full": full,
    }


# --------------------------------------------------------------------------
# Host RAM
# --------------------------------------------------------------------------


def host_memory(m: ModelSpec, c: RunConfig) -> dict[str, float]:
    out: dict[str, float] = {}
    out["fsdp_param_offload"] = m.total_params() * c.base_weight_bytes if c.param_offload else 0.0
    out["optimizer_offload"] = (
        m.lora_params(c.lora_rank, c.lora_targets) * c.trainable_bytes_per_param if c.optimizer_offload else 0.0
    )
    out["vllm_sleep_weights"] = (m.decoder_params() + m.embedding_params() + m.frozen_extra_params) * 2
    out["shm_model_copy"] = m.total_params() * 2 if c.use_shm else 0.0
    out["ray_data_python"] = 16 * GiB  # object store, dataloader, workers, tokenizer copies
    out["total"] = sum(out.values())
    return out


# --------------------------------------------------------------------------
# Time per training step
# --------------------------------------------------------------------------


def step_time(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> dict[str, float]:
    """Seconds per RL step. Rollout is bandwidth-bound decode plus compute-bound prefill."""
    cap = kv_capacity(m, c, gpu)
    n_groups = max(c.n_rollout_gpus // c.tp, 1)
    n_traj = c.prompts_per_step * c.n_per_prompt
    concurrent = max(1.0, min(c.max_num_seqs, cap["seqs_at_avg_context"], n_traj / n_groups))
    avg_ctx = c.avg_live_frac * c.context_budget
    weights_gpu = rollout_memory(m, c, gpu)["weights"]
    bytes_per_step = weights_gpu + concurrent * (avg_ctx * cap["kv_bytes_per_token_per_gpu"]
                                                 + cap["state_bytes_per_seq_per_gpu"])
    t_decode_step = bytes_per_step / (gpu.mem_bw_gbs * 1e9 * c.bw_eff)
    if c.tp > 1:
        t_decode_step += 2 * m.n_layers * c.tp_allreduce_us * 1e-6
    decode_tok_s = n_groups * concurrent / t_decode_step
    gen_total = n_traj * c.gen_tokens_per_traj
    prefill_flops = n_traj * c.obs_tokens_per_traj * 2 * m.matmul_params()
    t_prefill = prefill_flops / (c.n_rollout_gpus * gpu.bf16_tflops * 1e12 * c.mfu_prefill)
    t_rollout = (gen_total / decode_tok_s + t_prefill) * c.tail_factor
    # Training: forward 2N + recompute 2N + activation-grad 2N (frozen base: no weight grads).
    seg = min(c.context_budget, c.train_tokens_per_traj)
    attn_fwd = 4 * m.n_attn_layers * (seg / 2) * m.n_heads * m.head_dim  # QK^T and AV, causal mean
    lin = 6 if c.grad_checkpointing else 4
    train_flops_tok = lin * m.matmul_params() + 4 * attn_fwd
    fwd_flops_tok = 2 * m.matmul_params() + attn_fwd
    n_fwd_only = 1 + (1 if c.use_kl else 0)  # old log-prob (+ reference)
    tokens = n_traj * c.train_tokens_per_traj
    flops = tokens * (train_flops_tok + n_fwd_only * fwd_flops_tok)
    t_train = flops / (c.n_train_gpus * gpu.bf16_tflops * 1e12 * c.mfu_train)
    # Weight sync + offload round trip over PCIe.
    moved = (m.total_params() * c.base_weight_bytes / c.n_train_gpus) * 2 if c.param_offload else 0.0
    t_offload = moved / (gpu.pcie_gbs * 1e9)
    return {
        "concurrent_seqs_per_group": concurrent,
        "decode_tokens_per_s": decode_tok_s,
        "t_rollout_s": t_rollout,
        "t_train_s": t_train,
        "t_offload_s": t_offload,
        "t_step_s": t_rollout + t_train + t_offload,
        "train_tokens": tokens,
    }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------


def summarize(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> dict:
    tr = training_memory(m, c)
    ro = rollout_memory(m, c, gpu)
    kv = kv_capacity(m, c, gpu)
    st = step_time(m, c, gpu)
    vram = gpu.vram_gib * GiB
    return {
        "model": m.name,
        "gpu": gpu.name,
        "params_b": m.total_params() / 1e9,
        "lora_params_m": m.lora_params(c.lora_rank, c.lora_targets) / 1e6,
        "train_peak_gib": tr["total"] / GiB,
        "train_fits": tr["total"] <= vram * 0.95,
        "kv_pool_gib": kv["kv_pool_bytes"] / GiB,
        "kv_kib_per_token_gpu": kv["kv_bytes_per_token_per_gpu"] / KiB,
        "seqs_at_budget": kv["seqs_at_full_budget"],
        "seqs_at_avg": kv["seqs_at_avg_context"],
        "rollout_fits": ro["kv_pool"] > kv["bytes_per_seq_full"] and ro["headroom_outside_vllm"] >= 0,
        "decode_tok_s": st["decode_tokens_per_s"],
        "step_min": st["t_step_s"] / 60,
        "host_ram_gib": host_memory(m, c)["total"] / GiB,
        "train": {k: v / GiB for k, v in tr.items()},
        "rollout": {k: v / GiB for k, v in ro.items()},
        "time": st,
    }


def _fmt_bool(b: bool) -> str:
    return "yes" if b else "**NO**"


def breakdown_markdown(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> str:
    s = summarize(m, c, gpu)
    lines = [f"### {m.name} on {c.n_train_gpus}x {gpu.name} (LoRA r={c.lora_rank}, "
             f"budget {c.context_budget} tokens, TP={c.tp}, SP={c.sp})", ""]
    lines += ["Phase T (training), per GPU:", "", "| component | GiB |", "|---|---:|"]
    for k, v in s["train"].items():
        lines.append(f"| {k} | {v:.2f} |")
    lines += ["", "Phase R (rollout), per GPU:", "", "| component | GiB |", "|---|---:|"]
    for k, v in s["rollout"].items():
        lines.append(f"| {k} | {v:.2f} |")
    lines += [
        "",
        f"KV cache: {s['kv_kib_per_token_gpu']:.1f} KiB per token per GPU; "
        f"{s['seqs_at_budget']:.1f} trajectories at the full {c.context_budget}-token budget, "
        f"{s['seqs_at_avg']:.1f} at the average live context, per TP group.",
        f"Estimated step: {s['step_min']:.1f} min "
        f"(rollout {s['time']['t_rollout_s'] / 60:.1f}, train {s['time']['t_train_s'] / 60:.1f}, "
        f"offload {s['time']['t_offload_s']:.1f} s); decode {s['decode_tok_s']:.0f} tok/s.",
        f"Host RAM: {s['host_ram_gib']:.0f} GiB.",
    ]
    return "\n".join(lines)


KNOBS: list[tuple[str, dict]] = [
    ("baseline", {}),
    ("unfused logits (use_fused_kernels=False)", {"fused_logprob": False}),
    ("no gradient checkpointing", {"grad_checkpointing": False}),
    ("fp32 base weights (verl actor default)", {"base_weight_bytes": 4}),
    ("LoRA rank 8", {"lora_rank": 8}),
    ("LoRA rank 128", {"lora_rank": 128}),
    ("micro-batch 32k tokens", {"max_token_len_per_gpu": 32768}),
    ("Ulysses SP=2, micro-batch 32k", {"sp": 2, "max_token_len_per_gpu": 32768}),
    ("vLLM TP=1 (two replicas)", {"tp": 1}),
    ("gpu_memory_utilization 0.70", {"gpu_memory_utilization": 0.70}),
    ("context budget 8k", {"context_budget": 8192, "train_tokens_per_traj": 9000, "obs_tokens_per_traj": 7000}),
    ("context budget 32k", {"context_budget": 32768, "train_tokens_per_traj": 26000,
                            "obs_tokens_per_traj": 22000, "max_token_len_per_gpu": 32768}),
    ("KL on (reference pass)", {"use_kl": True}),
    ("no param offload", {"param_offload": False}),
]


def isolate_knobs(m: ModelSpec, c: RunConfig, gpu: GPUSpec) -> str:
    """Change one knob at a time against the baseline and report what moves."""
    base = summarize(m, c, gpu)
    rows = ["| change (one knob) | train peak GiB | fits | KV pool GiB | trajs @budget | step min | host RAM GiB |",
            "|---|---:|:-:|---:|---:|---:|---:|"]
    for label, delta in KNOBS:
        s = summarize(m, replace(c, **delta), gpu)
        d_train = s["train_peak_gib"] - base["train_peak_gib"]
        rows.append(
            f"| {label} | {s['train_peak_gib']:.1f} ({d_train:+.1f}) | {_fmt_bool(s['train_fits'] and s['rollout_fits'])} "
            f"| {s['kv_pool_gib']:.1f} | {s['seqs_at_budget']:.1f} | {s['step_min']:.1f} | {s['host_ram_gib']:.0f} |"
        )
    return "\n".join(rows)


def model_ladder(models: list[str], c: RunConfig, gpu: GPUSpec) -> str:
    rows = ["| model | params (B) | LoRA (M) | KV KiB/token (whole model) | train peak GiB | KV pool GiB "
            "| trajs @budget | step min | fits |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:-:|"]
    for key in models:
        m = MODELS[key]
        s = summarize(m, c, gpu)
        rows.append(
            f"| {m.name} | {s['params_b']:.1f} | {s['lora_params_m']:.0f} | {m.kv_bytes_per_token() / KiB:.0f} "
            f"| {s['train_peak_gib']:.1f} | {s['kv_pool_gib']:.1f} | {s['seqs_at_budget']:.1f} | {s['step_min']:.1f} "
            f"| {_fmt_bool(s['train_fits'] and s['rollout_fits'])} |"
        )
    return "\n".join(rows)


def _parse_overrides(pairs: list[str]) -> dict:
    fields = {f.name: f.type for f in dataclasses.fields(RunConfig)}
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        if k not in fields:
            raise SystemExit(f"unknown knob {k!r}; known: {', '.join(sorted(fields))}")
        cur = getattr(RunConfig(), k)
        if isinstance(cur, bool):
            out[k] = v.lower() in ("1", "true", "yes")
        else:
            out[k] = type(cur)(v)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    ap.add_argument("--hf-config", help="read the architecture from a config.json instead of --model")
    ap.add_argument("--gpu", default="rtx5090", choices=sorted(GPUS))
    ap.add_argument("--set", nargs="*", default=[], metavar="KNOB=VALUE", help="override RunConfig fields")
    ap.add_argument("--report", choices=["breakdown", "knobs", "ladder", "all", "json"], default="all")
    args = ap.parse_args(argv)
    m = model_from_hf_config(args.hf_config) if args.hf_config else MODELS[args.model]
    c = replace(RunConfig(), **_parse_overrides(args.set))
    gpu = GPUS[args.gpu]
    if args.report == "json":
        print(json.dumps(summarize(m, c, gpu), indent=2, default=float))
        return
    if args.report in ("breakdown", "all"):
        print(breakdown_markdown(m, c, gpu), "\n")
    if args.report in ("knobs", "all"):
        print(isolate_knobs(m, c, gpu), "\n")
    if args.report in ("ladder", "all"):
        print(model_ladder(["qwen3-4b", "qwen3-8b", "qwen3.5-9b", "qwen3-14b"], c, gpu))


if __name__ == "__main__":
    main()
