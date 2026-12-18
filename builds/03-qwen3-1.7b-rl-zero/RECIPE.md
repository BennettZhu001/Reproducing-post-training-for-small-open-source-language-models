# Recipe card: GRPO RL-Zero on Qwen3-1.7B-Base

This file records what we reproduce, where every number comes from, what the paper leaves
unstated and how we filled each gap, and what the run should cost on our hardware.

## 1. Reference and why this one

**Reference:** the GRPO baseline in *No Prompt Left Behind: Exploiting Zero-Variance Prompts in
LLM Reinforcement Learning via Entropy-Guided Advantage Shaping* (Le et al., ICLR 2026,
[arXiv 2509.21880](https://arxiv.org/abs/2509.21880)), Table 2, small-scale setting:
Qwen3-1.7B-Base trained from the base checkpoint (no SFT) on the MATH train split.

Several 2025-26 papers run GRPO on Qwen3-1.7B-Base. We chose this one because it is the only
candidate that has all four things a reproduction needs:

| Candidate | Framework | Full hyperparameters | Hardware | Benchmarks for the GRPO run |
|---|---|---|---|---|
| **No Prompt Left Behind** (chosen) | verl | yes (Table 5) | 4x RTX 3090, consumer like ours | 6 math sets, Acc@8 and Pass@8 |
| G2RL ([2512.15687](https://arxiv.org/abs/2512.15687)) | not named | partly (no steps, no GPUs) | not stated | 4 math sets, pass@1 |
| FRPO ([2601.10201](https://arxiv.org/abs/2601.10201)) | vLLM + unnamed trainer | partly (no clip, no KL coef) | 4x8 H20 | pass@16 only |
| Co-rewarding GT baseline ([2508.00410](https://arxiv.org/abs/2508.00410)) | verl | partly | 4x H100 | 1.7B numbers in an appendix table we could not read online |

We use G2RL's GRPO baseline as an independent cross-check (§3), since it trains the same model on
the same data with different knobs (KL 0.001, lr 5e-7, 16 samples, 8k tokens).

## 2. Paper setting → verl 0.10.0 key

All rows are in [configs/grpo_math_qwen3_1p7b.yaml](configs/grpo_math_qwen3_1p7b.yaml), tagged `[paper]`.

| Paper (Table 5, 1.7B column) | Value | verl key |
|---|---|---|
| Training data | MATH train, 7,500 problems | `data.train_files` |
| Prompts per rollout batch | 512 | `data.train_batch_size` |
| Samples per prompt | 8 | `actor_rollout_ref.rollout.n` |
| Mini-batch | 32 prompts → 16 optimizer steps per batch | `actor_rollout_ref.actor.ppo_mini_batch_size` |
| Epochs / optimizer steps | 3 / 672 (= 42 batches x 16) | `trainer.total_epochs` |
| Max response length | 4,096 tokens | `data.max_response_length` |
| Optimizer, LR | AdamW, 3e-6 | `actor.optim.lr` |
| Warmup, schedule | 10 steps, cosine | `actor.optim.lr_warmup_steps`, `lr_scheduler_type` |
| Clip ratios | ε_low 0.20, ε_high 0.28 (clip-higher) | `actor.clip_ratio_low/high` |
| Loss aggregation | token-level | `actor.loss_agg_mode: token-mean` |
| KL | none | `actor.use_kl_loss: false`, `algorithm.use_kl_in_reward: false` |
| Advantage | GRPO, group mean and std | `algorithm.adv_estimator: grpo` |
| Rollout sampling | temperature 1.0, top-p 1.0 | `rollout.temperature`, `rollout.top_p` |
| Validation sampling | 8 samples, temperature 1.0, top-p 0.7 | `rollout.val_kwargs` |
| Reward | binary, verified against the reference answer | `reward.custom_reward_function` |

## 3. Targets

Acc@8 = mean accuracy over 8 samples (an unbiased pass@1 estimate); Pass@8 as printed in the paper.

| Benchmark | Problems | Paper GRPO Acc@8 | Paper GRPO Pass@8 | RL-ZVP Acc@8 | G2RL GRPO pass@1 (cross-check) |
|---|---|---|---|---|---|
| MATH500 | 500 | 69.09 | 84.05 | 70.98 | 63.5 |
| AIME24 | 30 | 8.75 | 17.24 | 12.50 | 7.5 |
| AIME25 | 30 | 4.17 | 6.67 | 6.25 | 4.6 |
| AMC23 | 40 | 42.19 | 72.00 | 48.75 | 31.2 |
| Minerva | 272 | 29.09 | 43.19 | 29.96 | – |
| OlympiadBench | 674 | 33.20 | 50.52 | 35.11 | – |
| **Average of 6** | | **31.08** | **45.61** | **33.93** | |

**How precise are these numbers?** The unit of evidence is the problem, not the sample. A rough
95% half-width for Acc@8 is 2 x 0.38 / sqrt(problems): about ±3.3 points on MATH500, ±2.9 on
OlympiadBench, ±4.6 on Minerva, but ±7 to ±12 on AIME and AMC. So AIME and AMC numbers are
reported and never used to judge the run.

**Pass criteria** (final checkpoint, paper protocol, in [eval/targets.json](eval/targets.json)):
MATH500 ≥ 66.0, OlympiadBench ≥ 30.0, Minerva ≥ 25.0, six-benchmark average ≥ 28.5 (Acc@8).
These sit about one 95% half-width below the paper. We judge the *final* checkpoint while the
paper reports the *best* validation checkpoint for MATH500, Minerva and AMC23, so meeting these
with the final checkpoint is a slightly stricter test than the paper's own.

## 4. Assumptions: what the paper does not state

Each one is a single flag, and each one is a likely cause if the run misses its targets.

| ID | Gap | Our choice | Alternative and how to test it |
|---|---|---|---|
| A1 | Prompt | verl's default MATH prompt: the problem, then "Let's think step by step and output the final answer within \boxed{}." as one user turn in plain ChatML, no system prompt | SimpleRL-Zoo's system prompt "Please reason step by step, and put your final answer within \boxed{}." Change `INSTRUCTION` and the row builder in `data/prepare_data.py` |
| A2 | Reward verifier | verl's default scorer for MATH-lighteval: last `\boxed{}` plus string normalisation (`GRADER=lighteval`) | `GRADER=math_verify` or `union`. Both verdicts are logged every step (`acc_lighteval`, `acc_math_verify`), so the gap is visible without a rerun |
| A3 | Unit of "10 warmup steps" | verl steps the LR scheduler once per rollout batch, so 10 = 10 of 42 batches (24% of training) | If the authors meant optimizer steps, warmup is under one batch: `actor_rollout_ref.actor.optim.lr_warmup_steps=1` |
| A4 | Stop token for a base model | `<\|im_end\|>` added to `generation_config.json` (`scripts/prepare_model.py`) | Restore `generation_config.orig.json`. The eval script reports the truncation rate, which shows whether the base model stops on its own |
| A5 | Max prompt length, weight decay, grad clip, entropy bonus | 1,024 tokens, 0.01, 1.0, none (verl defaults) | Unlikely to matter at 42 batches |
| A6 | Definition of Pass@8 | Likely verl's validation `best@8`, a bootstrap that samples 8 of the 8 responses *with replacement*, so its expected value is 1 − (1 − c/8)^8 and it is biased low (c = 1 gives 0.66, not 1) | `eval/eval_math.py` reports both `best@8_verl` and the unbiased `pass@8` |
| A7 | Validation sets | The `math-ai` copies (1,546 problems in total; the paper mentions 1,534) and `HuggingFaceH4/MATH-500` | Counts are asserted in `data/prepare_data.py` |

## 5. Hardware fit (2x RTX 5090 32 GB + RTX 4090 48 GB)

**Roles.** The two 5090s train (FSDP across both, one vLLM engine per card). The 4090 evaluates
(base model now, checkpoints later) and can run the smoke test while the 5090s are busy. We do
not put the 4090 in the training job: FSDP synchronises every layer, so the slower card
(165 vs 209 dense bf16 TFLOPS) would gate both, and mixing compute capability 8.9 with 12.0 in
one NCCL group is an untested path in verl.

**What changes versus the paper.** Two GPUs instead of four; the global batch (512 x 8) and the
mini-batch (32 x 8) are the same, so the optimizer sees the same gradients. Only the micro-batch
split (by tokens, `ppo_max_token_len_per_gpu`) and floating-point reduction order differ.
Validation runs every 2nd batch instead of every batch, to save about 3 hours.

**Memory per 5090 (training phase).** fp32 params 6.9 GB + fp32 grads 6.9 GB + Adam moments
13.8 GB = 27.5 GB, sharded over 2 GPUs → 13.8 GB per card, plus about 2 to 3 GB of checkpointed
activations for a 16k-token micro-batch. The fused log-prob kernel avoids materialising the
16,384 x 151,936 logits (9.7 GB in fp32).

**Memory per 5090 (rollout phase).** FSDP state is parked in host RAM (`param_offload`,
`optimizer_offload`: about 28 GB of RAM in total, so 64 GB or more is advisable) and vLLM gets 70%
of the card: 22.4 GB − 3.4 GB weights ≈ 17 GB of KV cache. One token of KV costs
28 layers x 8 KV heads x 128 dims x 2 (K and V) x 2 bytes = 112 KiB, so the cache holds about
150k tokens, roughly 150 concurrent 1k-token responses per card.

**Time per batch (estimate; the smoke run measures the real numbers).**

| Phase | Work | Estimate |
|---|---|---|
| Rollout | 4,096 responses x ~800 tokens ≈ 3.3M tokens at ~10k tokens/s per card (decode is bandwidth-bound: 1.8 TB/s) | ~3 min |
| Old log-probs + update | ≈ 10 x 1.72e9 params x 3.6M tokens ≈ 6e16 FLOPs at ~35% of 2 x 209 TFLOPS | ~7 to 8 min |
| Validation (every 2nd batch) | 1,546 x 8 responses ≈ 10M tokens | ~9 min |

42 batches x ~11 min + 22 validations x ~9 min ≈ **10 to 12 hours**, one overnight run. On the
4090 alone (`N_GPUS=1 CUDA_VISIBLE_DEVICES=2`, which fits because 48 GB holds the unsharded
27.5 GB of state) expect about twice that.

## 6. What the logs should show

Metric names are verl 0.10's.

| Metric | Expected shape | What a deviation means |
|---|---|---|
| `critic/score/mean` (train reward) | rises fast in the first ~10 batches, then flattens around 0.65 to 0.75 | flat from the start: check the prompt and the stop token (A1, A4) |
| `val-core/math500/acc/mean@8` | rises within the first 4 to 6 batches, ends near 69 | |
| `response_length/mean` | roughly flat, ~600 to 1,000 tokens (the paper reports "minimal growth") | steady growth toward 4,096 means truncation; check `response_length/clip_ratio` |
| `response_length/clip_ratio` | near 0 after the first few batches | high: answers run past 4,096 tokens and get zero reward |
| `actor/entropy` | declines; clip-higher (0.28) slows the decline | collapse toward 0 by batch 15: exploration is gone |
| `actor/pg_clipfrac`, `actor/ppo_kl` | small (pg_clipfrac ~0.001 to 0.01) | large: the 16 mini-batch steps per batch drift too far off-policy |
| `val-aux/*/acc_math_verify` vs `acc_lighteval` | within 1 to 3 points | a growing gap means the policy found a format one grader rewards and the other does not |
| `training/rollout_probs_diff_mean` | small and stable | vLLM vs FSDP numerics mismatch (relevant for Thread 4's TIS ablation) |

## 7. If the run misses

Check the cheapest explanations first:

1. **Measurement.** Re-evaluate with `eval/eval_math.py`, compare `best@8_verl` with the paper's
   Pass@8 (A6), compare both graders, and compare the best validation checkpoint with the final.
2. **Prompt (A1)**, then **warmup (A3)**, then **grader (A2)**: one flag each, rerun.
3. Only then suspect the stack: `training/rollout_probs_diff_mean`, NaNs, or truncation.
