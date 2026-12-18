# Design notes

Why the control recipe is what it is, what each knob isolates, how the numbers are judged, and
what the compute costs. Read with `configs/base.yaml` and `configs/knobs.yaml` open: every claim
about a setting points at a key there.

## 1. The control recipe, one component at a time

The control is `base.yaml` plus the control value of every knob. Each row below says what the
component does to the whole system and what would happen without it.

| component | setting | effect on the system, isolated |
|---|---|---|
| base model | Qwen3-4B-Base, re-templated to ChatML with `<|im_end|>` as EOS (`scripts/prepare_base.py`) | Base, not Instruct, so RL-Zero (R4) and the SFT start differ only by the warm-up. The EOS patch makes generation stop at the end of the assistant turn; without it, base-model rollouts run to `max_response_length` and every reward is computed on truncated text. Every descendant (SFT, RL exports) inherits the same template, so eval prompts are identical across runs. |
| SFT warm-up | ~6.5k examples (MATH 2k, GSM8K 1k, sandbox-verified code 1.5k, IF 2k), 2 epochs, LR 1e-5 cosine, full FT | Teaches formats (`\boxed{}`, one fenced code block, following a stated constraint), not new skills. Measured directly by R4: RL-Zero's step-0 format-error rate and how many steps it needs to catch up. |
| advantage | GRPO: (r − mean) / std within each group of 8 | Control is original GRPO so that Dr. GRPO (R1) is a change *away* from it. |
| loss aggregation | `seq-mean-token-mean`: average over tokens in a sequence, then over sequences | GRPO's 1/\|o\| per-sequence weighting. Paired with the advantage choice above, this is exactly the objective Dr. GRPO criticises. |
| batch | 64 prompts × 8 samples = 512 rollouts per step | 8 samples give a usable baseline (a group of 8 at pass-rate 0.5 is all-same with probability 2 × 0.5⁸ ≈ 0.8%). 64 prompts keep a step under ~3 min on one GPU. |
| updates per step | mini-batch 16 prompts → 4 optimizer steps per batch | With one update per batch the importance ratio is exactly 1, clipping never fires, and R2 (clip-higher) would be a no-op by construction. Four updates make the clip bound matter. |
| clipping | ε = 0.2 both sides | Standard PPO; R2 moves only the upper bound. |
| KL | none (no KL loss, no KL in reward) | Current RLVR practice (DAPO, Dr. GRPO) and one less moving part; drift is measured instead (MMLU-Pro column of the forgetting matrix). |
| rollout correction | token-level truncated IS, cap 2.0 | vLLM samples in bf16 with its own kernels; the trainer's recomputed log-probs differ slightly, so "on-policy" data is a little off-policy. Same correction in every arm, so it cancels in comparisons. |
| sampling | temperature 1.0, top-p 1, no top-k | Unbiased samples from the policy: the policy-gradient estimator assumes the rollouts come from π itself. |
| lengths | prompt ≤ 1024, response ≤ 4096 | Long enough that truncation is rare for a non-thinking 4B model, so it does not silently become part of the reward. Watch `response_length/clip_ratio`. |
| parametrization | LoRA r32, α32, all linear layers, LR 1e-5, base held in fp32 | One 32 GB GPU per run (§4), which doubles the number of arms. LR is ~10× full-FT's (LoRA Without Regret, Thinking Machines 2025). fp32 base because verl casts adapters to the base dtype, and bf16 adapters lose ~1e-5 Adam steps to rounding. |
| LR schedule | 5 warm-up steps, then constant, grad clip 1.0, no weight decay | Constant LR means stage boundaries are not confounded with a decaying schedule. |
| in-loop validation | greedy, every 20 steps, on held-out math, code AND IF | Every run gets cross-domain transfer and forgetting curves for free, not just end points. |
| verifiers | strict math (last box, Math-Verify), all unit tests, IF constraint checker | The "gold" checkers. The hacking lab weakens exactly one of them per run. |

## 2. One knob at a time

A **knob** is a bundle of verl keys that only make sense together (Dr. GRPO's length change needs
a loss mode *and* a constant; full fine-tuning needs a different LR, offload policy and GPU
count). Each knob has a control value and named variants in `knobs.yaml`. A run with
`compare_to` changes exactly one knob relative to that run, and `launch.py check` verifies this
on the fully resolved overrides. Two consequences:

- A comparison can never be contaminated by an accidental second difference (a forgotten seed, a
  different data file).
- Composite methods are split. Dr. GRPO is two changes, so it is a 2×2 factorial:

  | | std norm on | std norm off |
  |---|---|---|
  | 1/\|o\| on | A0 | R1a |
  | 1/\|o\| off | R1b | R1ab (= Dr. GRPO) |

  Main effect of dropping std = ½[(R1a − A0) + (R1ab − R1b)]; interaction = (R1ab − R1a) − (R1b − A0).
  `analysis/ablation_table.py` computes these per problem, so each has a paired SE. Tier 1 runs
  only A0 and R1ab (the bundle); tier 2 adds R1a and R1b.

Stage order (R5) is not a knob: S_A and S_B are pipelines whose stage-1 runs are the domain
controls A0 and I0, and later stages continue the previous stage's LoRA adapter with a fresh
optimizer. The check also verifies that a pipeline stage and the domain's control differ only in
the starting weights.

## 3. What each knob should move (and what would surprise us)

Accuracy is a weak signal at this scale (§5): a real 2-point effect can sit inside the noise. So
every knob has a **mechanism metric**: the quantity the method claims to change, which moves far
more clearly. A knob that does not move its own mechanism metric is a broken run, not a null result.

| knob | mechanism metric | expected direction | how to read a surprise |
|---|---|---|---|
| seed (A0_s2/s3) | accuracy spread | ~0 | a large spread makes every other accuracy row "within noise"; report it first |
| R1a no std norm | grad norm; accuracy by pass-rate bucket | lower weight on near-0 and near-1 pass-rate prompts | if nothing changes, the batch has few such prompts: check the pass-rate histogram |
| R1b no length norm | length of **wrong** answers over training (`len_wrong` from `hack_rate.py`) | stops growing | if lengths still grow, the growth is not the normalisation bias |
| R2 clip-higher | `actor/entropy` | decays more slowly | if entropy is unchanged, check `actor/pg_clipfrac`: the upper clip may rarely be active |
| R3a offline filter | zero-advantage group fraction (`hack_rate.py --zero-adv`) | drops from the profile's prediction 1 − p⁸ − (1 − p)⁸ to near 0 at the start | rises again as training solves prompts: the filter is stale by design |
| R3b dynamic sampling | accuracy per GPU-hour, not per step | more learning per step, more generation per step | a win per step but a loss per hour is still a loss on this hardware |
| R4 RL-Zero | step-0 format errors; steps to reach A0's step-40 accuracy | many format errors, then catches up | if it never catches up, the warm-up is teaching more than format |
| R0 full FT | accuracy at equal steps; drop on untrained domains | similar in-domain; possibly more forgetting | if LoRA is far behind, LoRA (not the algorithm) caps every other row |

## 4. Memory: why LoRA, and why one GPU per run

Qwen3-4B: 36 layers, hidden 2560, MLP 9728, 32 query heads and 8 KV heads of dim 128, vocab 151,936.

- **Full fine-tuning** needs fp32 master weights + grads + two Adam moments = 16 B/param × 4.0B = 64 GB
  before activations: more than both 5090s combined. R0 and the SFT warm-up therefore shard over
  both GPUs and keep the optimizer state and step on the CPU (FSDP2 CPU offload), which needs
  ~80 GB of free system RAM.
- **LoRA r32 on all linear layers** adds r × (in + out) parameters per matrix:
  q 32 × (2560 + 4096) = 213k, k and v 32 × (2560 + 1024) = 115k each, o 213k, gate and up
  32 × (2560 + 9728) = 393k each, down 393k → 1.83M per layer × 36 = **66M trainable (1.6%)**;
  their Adam state is ~1 GB. The fp32 frozen base (16 GB) is offloaded between phases.
- **vLLM** gets 60% of the GPU (19 GB) during generation: 8 GB of bf16 weights leaves ~9-10 GB of
  KV cache. One token costs 2 (K, V) × 36 layers × 8 heads × 128 × 2 B = 144 KiB, so ~65k tokens
  are resident: ~35 sequences of 1.8k tokens at once. The 512 rollouts are generated in waves,
  which is why generation is a large share of each step.
- **Logits** would dominate training activations (a 10k-token micro-batch × 151,936 vocab is 3 GB
  in bf16). verl 0.10 turns on fused LM-head kernels by default, which never materialise them;
  `ppo_max_token_len_per_gpu: 10240` and chunked entropy keep the unfused path safe too.

`scripts/smoke.sh` measures the real peak; if it is above ~30 GB, lower
`gpu_memory_utilization` to 0.5 in `knobs.yaml` (it is part of the parametrization knob, so all
LoRA arms change together).

## 5. Statistics: when is a difference real?

Three noise sources sit between "variant beat control by 2 points" and "the knob works":

1. **Which problems** are in the benchmark. Removed by *paired* comparison: both runs are scored on
   the same problems and we analyse per-problem differences.
2. **Which samples** were drawn at eval time. Shrunk by avg@n (MATH-500 n = 4, AIME n = 16).
3. **Which training run** you got (data order, rollout sampling, LoRA init). Only re-running with
   another seed measures it: A0_s2 and A0_s3.

Rough sizes for MATH-500 at ~70% accuracy: a per-problem score SD of ~0.4 gives a single-run SE of
0.4/√500 ≈ 1.8 pts and an unpaired difference SE of ~2.5 pts. Two runs' per-problem scores are
strongly correlated (ρ ≈ 0.7-0.8), so the paired SE is ~2.5 × √(1 − ρ) ≈ 1.1-1.4 pts. RL seed
spread at this scale is typically 1-2 pts. The verdict rule in `analysis/stats.py`:

> **better / worse** only if |Δ| > 2 × max(paired SE, seed floor); otherwise **within noise**.

So the bar is ~3-4 pts on MATH-500. Published effects of most single GRPO tweaks at 4B are of that
size or smaller, which is exactly why mechanism metrics (§3) are the primary read and accuracy is
the secondary one. The seed floor comes from only 1-3 seed pairs and is itself rough; it is
reported, not hidden.

The forgetting matrix uses the eval SEs of each cell and adds variances assuming independence,
which overstates SEs (cells share problems). Seed variance is not in those SEs: compare small BWT
values against the A0 seed spread.

## 6. Compute

Step time, math, worked through (also in `analysis/budget.py`): 512 rollouts × ~600 tokens ≈ 3e5
tokens. The update costs ~4 forward passes (old log-probs, forward, checkpoint recompute,
activation backward; LoRA skips base weight gradients) ≈ 4 × 2 × 4e9 × 3e5 ≈ 1e16 FLOPs ≈ 2 min at
~85 TFLOPS. Generation adds ~45-60 s. Defaults: math 180 s, code 210 s (sandbox), IF 120 s
(short answers), mix 170 s.

| set | runs | GPU-hours (5090) | wall-clock, two queues |
|---|---|---|---|
| tier 1 | 16 | 94 | 48 h (2.0 days) |
| tiers 1 + 2 | 23 | 161 | 83 h (3.5 days) |
| tiers 1 + 2 if steps are 2× slower | 23 | 322 | 167 h (7.0 days) |

The 4090 runs evals concurrently (~20-30 min per `full` suite per checkpoint), so it is not on the
critical path. If the smoke test shows ≥ 300 s per math step, run tier 1 first and decide on tier
2 from its results; cutting steps to 80 is the other lever (every arm together, never one arm).

## 7. Data and contamination

RL prompts: DAPO-Math-17k (math), KodCode-Light-RL-10K (code; ≥ 2 tests per problem, the first
shown in the prompt as an example), RLVR-IFeval (IF). Held-out in-loop validation: MATH-500,
300 KodCode problems, 300 IF prompts. All RL and SFT prompts are 8-gram decontaminated against
every eval benchmark (`data/decontaminate.py`, threshold 0.5 overlap); the report lands in
`$T4_DATA/rl/decontamination_report.json`. The SFT code examples come from a KodCode pool that is
disjoint from the RL split, and their reference solutions are re-run in the sandbox first.

## 8. Known risks

- **IF checkers** are open-instruct's own (`rewards/if_functions_oi.py`, verbatim, hash-pinned),
  quirks included: an empty answer passes the case constraints, a bold line counts as a bullet,
  forbidden words match as substrings. That keeps I0 equal to the standard Tulu 3 IF reward; the
  quirks are listed in `rewards/if_checkers.py` and are part of what H3 can exploit.
- **verl internals**: `trainer.rollout_data_dir` dumps do not include the reward's extra keys, so
  the hacking lab re-scores rollouts offline with the run's own reward settings (from
  `launch.json`). Deterministic verifiers make this exact; the LLM judge is not deterministic.
- **Concurrency**: two verl runs on one machine each start a private Ray instance with its own
  temp dir. Verified only by `scripts/smoke.sh`.
- **Licences**: KodCode is CC BY-NC 4.0.
