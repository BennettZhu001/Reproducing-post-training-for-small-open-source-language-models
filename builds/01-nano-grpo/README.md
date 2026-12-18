# Build 01 · Nano GRPO from scratch

A small, readable GRPO trainer for **Qwen2.5-0.5B-Instruct on GSM8K**, built on plain PyTorch + Hugging Face `transformers`, with optional colocated vLLM for fast generation. Every run fits on one RTX 5090 (32 GB).

The goal is understanding, not a leaderboard number. Each component of GRPO (group baseline, std normalisation, clipping, KL, loss aggregation) is a separate function with its own flag and its own test, so you can switch one off and see what it was doing. Two notes explain the code: one for the math and one for the GPU side.

## Status

| | |
|---|---|
| unit + end-to-end tests (CPU, tiny model) | **26 pass** in ~10 s |
| toy RL task (tiny random model) | reward 0.01 → 0.98 in 30 steps; negating the advantages drives it to 0.00 |
| full training script with the real Qwen2.5-0.5B (CPU) | runs end to end (eval → rollout → update → eval → save); with 400-token completions the first update has real reward variance and gradients |
| baseline accuracy, first 64 test questions (greedy, CPU) | 42.2% with the `\boxed{}` prompt |
| GPU runs (HF and vLLM backends) | **not run yet.** I have no GPU here. The vLLM path follows TRL 1.20's colocate mode but is untested |

## Quickstart

```bash
cd builds/01-nano-grpo
pip install -r requirements.txt            # torch 2.14, transformers 5.25.1
pip install vllm==0.35.0                   # optional, Linux + NVIDIA only
pytest                                     # ~10 s, CPU is fine

python -m nano_grpo.evaluate                                   # baseline accuracy
python -m nano_grpo.train --output_dir runs/baseline           # add --rollout_backend vllm for speed
python scripts/plot_metrics.py runs/baseline                   # -> runs/baseline/curves.png
python scripts/memory_budget.py                                # where the 32 GB go
```

The full guide, including the ablation menu and troubleshooting, is [docs/03_running.md](docs/03_running.md).

## Reading order

| file | lines | what you learn |
|---|---|---|
| [`nano_grpo/grpo.py`](nano_grpo/grpo.py) | ~200 | the objective: advantages, log-probs, clipped loss, $k_3$ KL, aggregation weights |
| [`docs/01_algorithm.md`](docs/01_algorithm.md) | | derivations: why each term is there, what removing it does |
| [`nano_grpo/rollout.py`](nano_grpo/rollout.py) | ~280 | generation with HF `generate` and with colocated vLLM, padding layout, weight sync |
| [`nano_grpo/train.py`](nano_grpo/train.py) | ~320 | the loop: rollout → reward → advantage → update → sync, and the three nested batch loops |
| [`docs/02_systems.md`](docs/02_systems.md) | | GPU memory, number formats, the batch hierarchy, why generation dominates, vLLM, two silent traps |
| [`nano_grpo/rewards.py`](nano_grpo/rewards.py), [`data.py`](nano_grpo/data.py), [`evaluate.py`](nano_grpo/evaluate.py) | ~250 | the verifier, prompts, greedy pass@1 |
| [`tests/`](tests) | | one property per test; `test_learning.py` is the "does it learn at all" check |
| [`docs/04_expected_results.md`](docs/04_expected_results.md) | | what I measured, published reference points, the curves to expect, debugging by symptom |

## One training step

```
16 questions ──► generate 8 completions each (T = 1) ──► 128 completions
                                                            │  reward = 1[correct] + 0.1·1[has \boxed{}]
                                                            ▼
                 A_i = (r_i − mean_group) / std_group  ◄────┘   (8 completions of one question = one group)
                                                            │
       loss = Σ_i w_i Σ_t −min(ρ_it A_i, clip(ρ_it) A_i) + β·k3      (ρ ≡ 1 by default: on-policy)
                                                            │
                 AdamW step on fp32 master weights ◄────────┘   bf16 autocast, micro-batches of 8
                                                            │
                 copy weights into vLLM (if used) ◄─────────┘
```

## Two findings from building it

1. **The popular XML-tag prompt gives Qwen2.5-0.5B no learning signal.** With the system prompt of the widely copied GRPO GSM8K demo (`<reasoning>…</reasoning><answer>…</answer>`), the model produced no `<answer>` tag in 64 samples at temperature 1. Repeating the instruction in the user message did not help either. Every group then has identical rewards, every advantage is exactly 0, and GRPO cannot start. With Qwen's own `\boxed{}` prompt the same model is right 42% of the time greedily, so the default here is `--prompt_style boxed`. The XML prompt stays available as an instructive failure.
2. **Qwen's `generation_config.json` silently changes the sampler.** It ships `top_k=20, top_p=0.8, temperature=0.7, repetition_penalty=1.1`, and transformers fills in any sampling knob you do not set from it. Training on samples from that distorted distribution, while differentiating the plain softmax, makes "on-policy" GRPO off-policy with no error. The trainer sets every knob explicitly, and a test checks the sampler's scores equal `logits / T`.

## References

* Shao et al. 2024, DeepSeekMath (GRPO), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
* Yu et al. 2025, DAPO, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
* Liu et al. 2025, Dr. GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
* The GRPO GSM8K demo whose XML prompt we test: [gist by willccbb](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb)
* TRL's GRPO trainer (defaults compared against): [huggingface/trl](https://github.com/huggingface/trl)
* Qwen2.5 model card numbers: [Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm)
