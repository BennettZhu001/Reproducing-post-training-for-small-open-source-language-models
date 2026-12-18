"""The training loop.  python -m nano_grpo.train --help

One training step:

    1. sample B questions                          data.PromptSampler
    2. generate G completions for each             rollout.*Engine.generate
    3. score each completion                       rewards.gsm8k_reward
    4. advantages within each group                grpo.group_advantages
    5. policy-gradient update(s) on the batch      grpo_update (below)
    6. copy new weights into the generator         engine.sync_weights (vLLM only)
"""

from __future__ import annotations

import os

import torch

from .config import Config, parse_config
from .data import PromptSampler, build_prompts, filter_long_prompts, load_gsm8k
from .evaluate import evaluate
from .grpo import completion_logprobs, group_advantages, grpo_token_loss, sequence_weights
from .rewards import gsm8k_reward
from .rollout import RolloutBatch, autocast, make_engine
from .utils import Logger, Timer, peak_memory_gb, set_seed

# --------------------------------------------------------------------------- #
# Models                                                                      #
# --------------------------------------------------------------------------- #


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_policy(cfg: Config, device: torch.device):
    """fp32 "master" weights + bf16 autocast for the math.

    Why not keep the weights in bf16 (half the memory)? An Adam step moves a
    weight by about lr = 2e-6. bf16 keeps 8 significant bits, so next to 0.02
    the representable numbers are 1.2e-4 apart: an update 60x smaller than the
    gap rounds back to the old value, every step, forever. Training would
    silently do nothing. docs/02_systems.md §2 has the measured demo.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=torch.float32).to(device)
    if cfg.gradient_checkpointing:
        enable_checkpointing(model)
    model.train()
    return model


def enable_checkpointing(model) -> None:
    """Keep only each layer's input during the forward pass and recompute the
    rest during backward: ~1/3 more compute, far less activation memory."""
    model.activation_checkpointing_enable({"use_reentrant": False})  # gradient_checkpointing_enable before transformers v5


def load_reference(cfg: Config, device: torch.device):
    """Frozen copy of the initial policy for the KL penalty. bf16 is fine: it is never updated."""
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    ref = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device).eval()
    ref.requires_grad_(False)
    return ref


def make_optimizer(policy, cfg: Config):
    opt = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.weight_decay,
        fused=torch.cuda.is_available(),  # one kernel for all params instead of a Python loop
    )
    warmup = max(1, cfg.warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    return opt, sched


# --------------------------------------------------------------------------- #
# The update                                                                  #
# --------------------------------------------------------------------------- #


def _trim(prompt_ids, prompt_mask, completion_ids, completion_mask):
    """Drop columns that are padding in every row of this micro-batch (pure speed, no effect on math)."""
    p_keep = prompt_mask.any(0).nonzero()
    p0 = int(p_keep[0]) if len(p_keep) else prompt_mask.shape[1] - 1
    c_keep = completion_mask.any(0).nonzero()
    c1 = int(c_keep[-1]) + 1 if len(c_keep) else 1
    return prompt_ids[:, p0:], prompt_mask[:, p0:], completion_ids[:, :c1], completion_mask[:, :c1]


def _forward(model, batch: RolloutBatch, idx: torch.Tensor, cfg: Config, device, with_entropy=False):
    """log pi(o_t) for the rows `idx` of the batch. Returns (logp [b, c], mask [b, c], entropy, c)."""
    p_ids, p_mask, c_ids, c_mask = _trim(
        batch.prompt_ids[idx], batch.prompt_mask[idx], batch.completion_ids[idx], batch.completion_mask[idx]
    )
    input_ids = torch.cat([p_ids, c_ids], dim=1).to(device)
    attention_mask = torch.cat([p_mask, c_mask], dim=1).to(device)
    with autocast(device):
        logp, ent = completion_logprobs(
            model, input_ids, attention_mask, c_ids.shape[1], cfg.temperature, with_entropy=with_entropy
        )
    return logp, c_mask.to(device).float(), ent, c_ids.shape[1]


@torch.no_grad()
def _all_logprobs(model, batch: RolloutBatch, cfg: Config, device) -> torch.Tensor:
    """log-probs for every completion token of the batch under `model`, no grad. [N, C] (C = full width)."""
    out = torch.zeros(batch.completion_ids.shape, device=device)
    for start in range(0, batch.size, cfg.micro_batch_size):
        idx = torch.arange(start, min(start + cfg.micro_batch_size, batch.size))
        logp, _, _, c = _forward(model, batch, idx, cfg, device)
        out[idx.to(device), :c] = logp
    return out


def grpo_update(policy, optimizer, batch: RolloutBatch, advantages: torch.Tensor, cfg: Config, ref_model=None) -> dict:
    """Policy-gradient update(s) on one rollout batch. Returns averaged stats.

    Three nested loops, each with its own job:
      ppo_epochs   x  passes over the batch           (reuse the samples mu times)
      minibatches  x  optimizer steps per pass        (each sees N / minibatches sequences)
      micro-batches   forward/backward chunks         (memory only; gradients accumulate)
    With ppo_epochs = minibatches = 1 (the default) there is exactly one
    optimizer step per rollout batch and the update is exactly on-policy.
    """
    device = next(policy.parameters()).device
    N = batch.size
    advantages = advantages.to(device)
    on_policy = cfg.ppo_epochs == 1 and cfg.minibatches == 1

    # pi_old: the policy that generated the batch. Fully on-policy, it IS the
    # current policy, so we reuse logp.detach() and skip a forward pass.
    old_logp = None if on_policy else _all_logprobs(policy, batch, cfg, device)
    ref_logp = _all_logprobs(ref_model, batch, cfg, device) if cfg.beta > 0 else None
    sampler_logp = batch.sampler_logprobs.to(device) if batch.sampler_logprobs is not None else None

    sums: dict[str, float] = {}
    n_tokens, n_tokens_first_pass, ratio_max = 0.0, 0.0, 0.0

    def acc(key, value):
        sums[key] = sums.get(key, 0.0) + float(value)

    grad_norms = []
    mb_size = N // cfg.minibatches
    for epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(N) if not on_policy else torch.arange(N)
        for m in range(cfg.minibatches):
            mb = perm[m * mb_size : (m + 1) * mb_size]
            # weights are computed over the whole optimizer minibatch, BEFORE micro-batching
            w_all = sequence_weights(batch.completion_mask[mb], cfg.loss_agg, cfg.max_new_tokens).to(device)
            for s in range(0, len(mb), cfg.micro_batch_size):
                idx = mb[s : s + cfg.micro_batch_size]
                w = w_all[s : s + cfg.micro_batch_size]
                logp, mask, ent, c = _forward(policy, batch, idx, cfg, device, with_entropy=True)
                d_idx = idx.to(device)
                old = logp.detach() if old_logp is None else old_logp[d_idx, :c]
                ref = ref_logp[d_idx, :c] if ref_logp is not None else None
                tok_loss, st = grpo_token_loss(
                    logp, old, advantages[d_idx], cfg.clip_eps_low, cfg.clip_eps_high, cfg.beta, ref
                )
                # where() rather than multiply: a NaN on a padded position cannot leak into the sum
                tok_loss = torch.where(mask.bool(), tok_loss, torch.zeros_like(tok_loss))
                loss = (w.unsqueeze(-1) * tok_loss).sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss; see docs/04_expected_results.md (debugging)")
                loss.backward()

                # ---- stats (token-weighted means) ----
                ntok = mask.sum().item()
                n_tokens += ntok
                n_tokens_first_pass += ntok if epoch == 0 else 0.0
                acc("loss", loss.item())
                acc("entropy", (ent * mask).sum().item())
                acc("clipfrac", (st["clipped"] * mask).sum().item())
                ratio_max = max(ratio_max, (st["ratio"] * mask).max().item())
                if "kl" in st:
                    acc("kl", (st["kl"] * mask).sum().item())
                if sampler_logp is not None and epoch == 0:
                    # sampler (vLLM) vs trainer, both for the SAME weights pi_old: pure numerics, no policy drift
                    diff = (sampler_logp[d_idx, :c] - old) * mask
                    acc("mismatch_kl", diff.sum().item())
                    acc("mismatch_abs", diff.abs().sum().item())

            grad_norms.append(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    n_steps = cfg.ppo_epochs * cfg.minibatches
    stats = {
        "loss": sums["loss"] / n_steps,
        "entropy": sums["entropy"] / n_tokens,
        "clipfrac": sums["clipfrac"] / n_tokens,
        "ratio_max": ratio_max,
        "grad_norm": sum(grad_norms) / len(grad_norms),
    }
    if "kl" in sums:
        stats["kl"] = sums["kl"] / n_tokens
    for k in ("mismatch_kl", "mismatch_abs"):
        if k in sums:
            stats[k] = sums[k] / n_tokens_first_pass
    return stats


# --------------------------------------------------------------------------- #
# Main loop                                                                   #
# --------------------------------------------------------------------------- #


def run(cfg: Config) -> None:
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")  # allow TF32 for the few fp32 matmuls outside autocast
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device} backend={cfg.rollout_backend} B={cfg.prompts_per_step} G={cfg.group_size}")

    tokenizer = load_tokenizer(cfg.model_name)
    train_set, test_set = load_gsm8k("train"), load_gsm8k("test")
    for split in (train_set, test_set):
        build_prompts(split, tokenizer, cfg.prompt_style, cfg.enable_thinking)
    train_set = filter_long_prompts(train_set, tokenizer, cfg.max_prompt_tokens)
    eval_set = test_set[: cfg.eval_samples] if cfg.eval_samples else test_set
    final_eval_set = test_set[: cfg.final_eval_samples] if cfg.final_eval_samples else test_set

    policy = load_policy(cfg, device)
    ref_model = load_reference(cfg, device) if cfg.beta > 0 else None
    engine = make_engine(cfg, policy, tokenizer)  # vLLM claims its memory slice here, before Adam state exists
    optimizer, scheduler = make_optimizer(policy, cfg)
    logger = Logger(cfg)
    sampler = PromptSampler(train_set, cfg.prompts_per_step, cfg.seed)

    if cfg.eval_every:
        logger.log(0, evaluate(engine, eval_set, cfg))

    for step in range(1, cfg.num_steps + 1):
        with Timer() as t_step:
            examples = sampler.next_batch()

            # ---- 1-2. rollout ----
            with Timer() as t_gen:
                batch = engine.generate([ex.prompt for ex in examples], n=cfg.group_size)

            # ---- 3. reward ----
            golds = [ex.gold for ex in examples for _ in range(cfg.group_size)]
            infos = [
                gsm8k_reward(text, gold, cfg.prompt_style, cfg.correct_weight, cfg.format_weight)
                for text, gold in zip(batch.texts, golds)
            ]
            rewards = torch.tensor([i.reward for i in infos])

            # ---- 4. advantage ----
            advantages = group_advantages(rewards, cfg.group_size, cfg.adv_std_norm)

            # ---- 5. update ----
            with Timer() as t_upd:
                upd = grpo_update(policy, optimizer, batch, advantages, cfg, ref_model)
            scheduler.step()
            mem_train = peak_memory_gb()

            # ---- 6. weight sync ----
            with Timer() as t_sync:
                engine.sync_weights(policy)

        lengths = batch.lengths().float()
        metrics = {
            "reward": rewards.mean().item(),
            "acc": sum(i.correct for i in infos) / len(infos),
            "format": sum(i.formatted for i in infos) / len(infos),
            "frac_zero_std": (rewards.view(-1, cfg.group_size).std(1) == 0).float().mean().item(),
            "len": lengths.mean().item(),
            "len_max": lengths.max().item(),
            "truncated": batch.truncated.float().mean().item(),
            **upd,
            "lr": scheduler.get_last_lr()[0],
            "epoch": sampler.epoch,
            "time/rollout": t_gen.seconds,
            "time/update": t_upd.seconds,
            "time/sync": t_sync.seconds,
            "time/step": t_step.seconds,
            "gen_tokens_per_s": lengths.sum().item() / t_gen.seconds,
            "mem/train_peak_gb": mem_train,
        }
        logger.log(step, metrics)

        if cfg.log_samples_every and step % cfg.log_samples_every == 0:
            logger.log_samples(
                step,
                [
                    {"question": examples[i // cfg.group_size].question, "gold": golds[i], "completion": batch.texts[i],
                     "reward": infos[i].reward, "pred": infos[i].pred}
                    for i in range(0, 2 * cfg.group_size, cfg.group_size // 2)
                ],
            )
        if cfg.eval_every and step % cfg.eval_every == 0 and step != cfg.num_steps:
            logger.log(step, evaluate(engine, eval_set, cfg))
        if cfg.save_every and step % cfg.save_every == 0:
            save(policy, tokenizer, os.path.join(cfg.output_dir, f"step_{step}"))

    logger.log(cfg.num_steps, {f"{k}_final": v for k, v in evaluate(engine, final_eval_set, cfg).items()})
    save(policy, tokenizer, os.path.join(cfg.output_dir, "final"))


def save(policy, tokenizer, path: str) -> None:
    policy.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"[save] {path}")


def main(argv: list[str] | None = None) -> None:
    run(parse_config(argv))


if __name__ == "__main__":
    main()
