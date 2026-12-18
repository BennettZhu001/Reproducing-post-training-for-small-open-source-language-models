# 04 · Expected results, and how to debug when the curves look wrong

Three kinds of numbers appear below, labelled as such: **measured** (by me, in this repo, on CPU), **published** (by others, with their own setup), and **predicted** (my expectation for your GPU run, to be replaced by your measurements).

## 1. Measured in this repo (CPU, no GPU available)

| check | setup | result |
|---|---|---|
| toy RL task | tiny random Qwen2 (~100k params), reward = fraction of `a` characters, 8 prompts × G=8, 8 new tokens | reward per step: 0.01, 0.04, 0.04, 0.06, 0.09 … 0.86, 0.90, 0.93 … 0.98 (30 steps) |
| toy, off-policy | same, `ppo_epochs=2, minibatches=2` | 0.01 → 0.55 at step 9 → 1.00 by step 17 |
| toy, control | same, advantages negated | 0.01 → 0.00. The direction of learning is the sign of $A$, as it should be |
| baseline, `\boxed{}` prompt | Qwen2.5-0.5B-Instruct, greedy, first 64 test questions, 400 new tokens | **42.2%** correct, 82.8% contain `\boxed{}`, 14% truncated, 297 tokens on average |
| baseline, XML prompt | same, XML system prompt | **0%** correct, 0% formatted (the model writes plain prose) |
| XML prompt, sampled | first 16 train questions × 4 samples, T = 1 | 0 of 64 contain `<answer>`; `frac_zero_std` = 1.00 |
| XML in system + user message | same | 0 of 64 contain `<answer>` |
| full training script, short completions | real model, 4 questions × G=4, **128** new tokens, 2 steps | runs end to end (eval → rollout → update → eval → save). Every completion is truncated at 128 tokens, so every reward is 0, `frac_zero_std` = 1 and the gradient is exactly 0: a live demo of 01 §2 |
| full training script, step 1 | real model, 4 questions × G=4, 400 new tokens, lr 1e-6 | reward 0.175, train acc 12.5%, format 50%, `frac_zero_std` 0.25, entropy 0.41 nats/token, grad norm 3.1 (before clipping to 1.0). Step 2 did not run: my sandbox has 15 GB of RAM and fp32 training on CPU exceeds it once Adam's state exists |

Two things stand out. Sampling at T = 1 is much worse than greedy decoding: on those 4 training questions only half the samples even reach a `\boxed{}`. And the instruct model's entropy is low (~0.4 nats per token), so most tokens are near-deterministic and the variety within a group comes from a few branching points.

## 2. Published reference points

These used different prompts, answer checkers, token limits and sometimes the base model, so compare shapes and rough magnitudes, not decimals.

| source | setup | number |
|---|---|---|
| [Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm) | Qwen2.5-0.5B-Instruct, Qwen's GSM8K eval | 49.6% |
| same | Qwen2.5-0.5B base, 4-shot | 41.6% |
| comment on the [GRPO GSM8K demo gist](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb) (May 2025) | Qwen2.5-0.5B via TRL GRPO, β = 0.01, lr 2e-6, G = 8, 512 tokens | "51%~" after training on GSM8K train; the commenter says most of the gain was format adherence |
| same gist, another comment | Qwen2.5-0.5B with the XML prompt | "near 0% accuracy", model did not follow the XML format (consistent with our measurement) |
| [Binary beats tiered](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html) | Qwen2.5-0.5B base, SFT then GRPO with LoRA | 24.4% (base) → 49.7% (full-data GRPO run) |

## 3. Predicted shape of the baseline run

These are expectations from the GRPO dynamics in [01](01_algorithm.md) plus the references above, **not measurements**.

| metric | expected behaviour | red flag |
|---|---|---|
| `eval/accuracy` (greedy) | starts in the 40s; climbs over the first ~100–200 steps; ends roughly in the low-to-mid 50s, in line with the references | above ~65%: suspect the checker, read samples |
| `acc` (train, T = 1) | starts well below eval (~15–30% on this evidence), rises faster than eval because RL sharpens the sampling distribution | |
| `format` | rises toward 1.0 within tens of steps | stays flat while `acc` stays flat |
| `truncated` | falls (a truncated completion earns nothing) | rises with `len` |
| `len` | may drop early as truncations disappear, then level off | steady climb with `--loss_agg seq` would be the length bias of 01 §6 |
| `frac_zero_std` | rises slowly as more questions become always-solved | ≈ 1 from step 1 means no signal at all |
| `entropy` | slow decline from ~0.4 | halving within ~20 steps means the learning rate is too high |
| `grad_norm` | stable, often above `max_grad_norm` = 1 (so clipped; harmless with Adam, see 01 §6) | sudden spikes: look at that step's samples |
| `clipfrac` | exactly 0 with the default on-policy settings | non-zero when on-policy is a bug |
| `mismatch_kl` (vLLM only) | small and positive | large values point at a dtype or weight-sync problem |
| `loss` | **not meaningful.** With on-policy GRPO the loss value is $-\sum_i w_i A_i \lvert o_i\rvert$, which hovers near 0 whatever happens. Watch reward and accuracy instead | |

To compare with the references, plot `eval/accuracy` (and `eval/accuracy_final`) with `scripts/plot_metrics.py`. Once your baseline exists, replace this section with your measured curves.

## 4. Debugging by symptom

Work through these in order. They go from cheap checks to expensive ones.

1. **Run `pytest`.** If `test_learning.py` fails, the bug is in the trainer, not in GSM8K.
2. **Read `samples.jsonl`.** Is the extracted `pred` what you would extract by eye? Are completions cut off? Repetitive? Empty?
3. **Is there signal?** `frac_zero_std` near 1 means the reward cannot distinguish samples. Check the reward on samples by hand (`python -c "from nano_grpo.rewards import gsm8k_reward; ..."`).
4. **Is it on-policy?** `clipfrac` must be 0 with `ppo_epochs = minibatches = 1`. With vLLM, check `mismatch_kl`. A sampler that differs from the policy (01 §4, 02 §7 trap 1) is the most common silent bug.
5. **Is it the step size?** Rerun with `--lr 1e-6`. If `entropy` collapses and then reward stalls, the step was too big.
6. **Is it noise?** Two seeds of the same config can differ by several points of accuracy over a few hundred steps. Never conclude from one run.
