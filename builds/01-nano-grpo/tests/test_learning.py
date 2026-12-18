"""End to end: does the full loop (generate -> reward -> advantage -> update) actually learn?

Toy task with a random-init tiny model on CPU: reward = fraction of the
completion's characters that are the letter "a". A random policy over ~55
tokens starts near 1/55. If any piece of the pipeline is wrong (sign of the
advantage, misaligned log-probs, a mask off by one, the optimizer not
stepping), the reward does not climb.

This is the RL equivalent of "overfit one batch": run it whenever you change
the trainer. It takes ~20 s.
"""

import torch

from nano_grpo.config import Config
from nano_grpo.grpo import group_advantages
from nano_grpo.rollout import HFEngine
from nano_grpo.train import grpo_update, make_optimizer
from tiny import make_tokenizer, save_tiny


def toy_reward(text: str) -> float:
    return text.count("a") / max(1, len(text))


def run_toy(tmp_path, steps: int, **overrides) -> list[float]:
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    path = save_tiny(tmp_path)
    tok = make_tokenizer()
    policy = AutoModelForCausalLM.from_pretrained(path).train()
    cfg = Config(
        prompts_per_step=8, group_size=8, max_new_tokens=8, micro_batch_size=64, lr=3e-3, warmup_steps=1,
        gradient_checkpointing=False, **overrides,
    )
    engine = HFEngine(policy, tok, cfg)
    opt, sched = make_optimizer(policy, cfg)
    prompts = [f"<|im_start|>user\nsay {w}<|im_end|>\n<|im_start|>assistant\n" for w in "bcdefghi"]
    history = []
    for _ in range(steps):
        batch = engine.generate(prompts, n=cfg.group_size)
        rewards = torch.tensor([toy_reward(t) for t in batch.texts])
        grpo_update(policy, opt, batch, group_advantages(rewards, cfg.group_size), cfg)
        sched.step()
        history.append(rewards.mean().item())
    return history


def test_reward_goes_up(tmp_path):
    h = run_toy(tmp_path, steps=30)
    start, end = sum(h[:5]) / 5, sum(h[-5:]) / 5
    assert end > 0.3 and end > 5 * start, f"reward did not improve: {start:.3f} -> {end:.3f}"


def test_reward_goes_up_off_policy(tmp_path):
    """Same, reusing each batch for 2 epochs x 2 minibatches (exercises pi_old and clipping)."""
    h = run_toy(tmp_path, steps=20, ppo_epochs=2, minibatches=2)
    start, end = sum(h[:5]) / 5, sum(h[-5:]) / 5
    assert end > 0.3 and end > 5 * start, f"reward did not improve: {start:.3f} -> {end:.3f}"
