# Recipe card: OLMo-2-0425-1B RLVR

Everything Ai2 did in the RL part of the OLMo-2-1B pipeline, what each piece does, and
where our home setup deviates and why. Sources are linked at the end of `README.md`.

## 1. Lineage

```
OLMo-2-0425-1B (base)
  │ SFT   tulu-3-sft-olmo-2-mixture-0225, 2 epochs, lr 3e-5          GSM8K 52.1  MATH 13.2  IFEval 50.5
  ▼
OLMo-2-0425-1B-SFT
  │ DPO   olmo-2-0425-1b-preference-mix, dpo_norm, beta 5, lr 2.5e-6  GSM8K 59.0  MATH 14.1  IFEval 67.1
  ▼
OLMo-2-0425-1B-DPO ─────────────── init of RL stage 1  (our run e3)
  │ RLVR stage 1  RLVR-GSM-MATH-IF-Mixed-Constraints, 2,604 steps     (no published scores; run E1 measures them)
  ▼
OLMo-2-0425-1B-RLVR1 ───────────── init of RL stage 2  (our run e4)
  │ RLVR stage 2  RLVR-MATH, 2,604 steps
  ▼
OLMo-2-0425-1B-Instruct                                              GSM8K 68.3  MATH 20.7  IFEval 70.1
```

Two things the original roadmap had slightly off, which change what "reproduction" means:

* **RL starts from DPO, not SFT.** All published RL deltas are relative to the DPO model.
  Starting from SFT is a different experiment (kept as the optional ablation e6).
* **There are two RL stages**, and the final model is stage 2's last checkpoint. Ai2
  published checkpoints every **200** steps (`step_200` … `step_2600`) for both stages, not
  every 20. That is enough for a matched-step learning curve.

Each stage: 2,000,000 episodes ÷ (48 prompts × 16 samples) = 2,604 steps, ~43 h on 16 H100s.
Stage 1 sees each of its 29,946 prompts ~4.2 times; stage 2 sees each of its 7,500 MATH
prompts ~16.7 times.

## 2. The objective, piece by piece

For a prompt *x* the policy samples *G* = 16 responses *y₁…y₁₆* at temperature 1.0.

| Piece | Definition in open-instruct@65fc1b99 | What it does | What removing or changing it would isolate |
|---|---|---|---|
| Reward | *rᵢ* = 10 if the verifier accepts *yᵢ*, else 0; a response cut off at 2,048 tokens gets 0 without being verified (`non_stop_penalty`) | the only training signal | verifier strictness (see section 7) |
| Advantage | *Aᵢ* = (*rᵢ* − mean(*r*)) / (std(*r*) + ε) within the group | baseline + scale-free signal; the "10" cancels | `advantage_normalization_type` (Dr. GRPO uses no std) |
| Ratio | *ρᵢₜ* = π_θ(*yᵢₜ*) / π_old(*yᵢₜ*) per token | corrects for the policy moving between mini-batches | `num_mini_batches` (=1 makes ρ ≡ 1) |
| Clipped surrogate | max(−*Aᵢ ρᵢₜ*, −*Aᵢ* clip(*ρᵢₜ*, 0.8, 1.2)) | trust region per token | `clip_lower`, `clip_higher` |
| KL penalty | β · k3, k3 = e^(−*d*) − 1 + *d*, *d* = log π_θ − log π_ref, β = 0.01, π_ref = the init model | keeps the policy near DPO, guards against drift and hacking | `beta` (0 = no reference model at all) |
| Normalisation | sum over all response tokens in the mini-batch ÷ token count (`loss_denominator: token`) | long responses carry more weight than short ones | `loss_denominator` |
| Zero-variance groups | groups whose 16 rewards are all equal are dropped before packing | saves compute; those groups have *A* = 0 | `filter_zero_std_samples` (run e7) |
| Off-policy lag | generation runs one step ahead of training (`async_steps: 1`) | overlaps vLLM and learner time | `async_steps` |

One training step = 768 rollouts → 2 mini-batches of 384 → 2 AdamW updates at lr 5e-7
(constant, no warm-up, gradient clipping at 1.0). Because the learning rate is constant,
**step N of a truncated run is the same process as step N of Ai2's full run**, which is
what lets us compare against their `step_N` checkpoints instead of only their final model.

## 3. Every knob, official vs ours

Resolved by `scripts/launch.py`; `tests/test_launch.py` fails if any flag that affects
learning differs from Ai2's published command.

| Knob | Ai2 | Ours | Note |
|---|---|---|---|
| init | 1B-DPO (stage 1), 1B-RLVR1 (stage 2) | same | e5 starts stage 2 from our stage 1 |
| data | RLVR-GSM-MATH-IF-Mixed-Constraints; RLVR-MATH | same | `remap_verifier ifeval=ifeval_old` in stage 1 |
| prompts × samples / step | 48 × 16 = 768 | same | defines the optimisation; never shrink to fit hardware |
| mini-batches / step | 2 | same | |
| lr, schedule | 5e-7, constant | same | |
| β, KL estimator | 0.01, k3 | same | |
| temperature | 1.0 | same | |
| max prompt / response / pack | 2048 / 2048 / 4096 | same | |
| chat template, BOS | tulu, `--add_bos` | same | |
| seed | 1 | same | |
| clip, advantage norm, async, loss denominator, zero-std filter | 65fc1b99 defaults | pinned explicitly | open-instruct HEAD changed four of them |
| total episodes | 2,000,000 (2,604 steps) | 400 steps first (307,200) | budget; extendable with `--steps` |
| learners | 12 H100 (4 + 8 over 2 nodes) | 2 × 5090 (ZeRO-2) or 1 × 5090 + CPU Adam | placement only |
| vLLM | 1 engine, TP 4 | 1 engine, TP 1 on the 4090 or a 5090 | placement only |
| ZeRO++ zpg | 12 | 1 | only meaningful across nodes |
| save every | 200 steps | 100 steps | denser curve |

## 4. What Ai2 actually ran in April 2025 vs. the pinned "modern" command

The released checkpoints came from the legacy trainer `grpo_vllm_thread_ray_gtrl.py`
(open-instruct@745bf58d). Ai2 documents the `grpo_fast.py` command at 65fc1b99 as "a modern
reproduction" but publishes no numbers for it. Reading both trainers, the learning rule
differs in four ways. Each is a candidate explanation if run e3 lands off Ai2's curve, and
each is a one-flag ablation:

| | Legacy (produced the checkpoints) | 65fc1b99 (what we run) | Expected effect |
|---|---|---|---|
| Loss normalisation | token mean **per sequence**, then mean over sequences | token mean over the **whole mini-batch** | 65fc up-weights long responses relative to short ones |
| PPO ratio | old log-probs recomputed with the *current* policy inside each micro-batch, so ρ ≡ 1 and clipping never fires: plain REINFORCE + group baseline + KL | old log-probs computed once per step, so clipping is live on the 2nd mini-batch | small at lr 5e-7; clip fraction should be ~0 |
| Zero-variance groups | kept: they add only KL gradient but dilute the average | dropped (default `filter_zero_std_samples: true`) | 65fc takes larger effective steps when many groups are all-right or all-wrong; run e7 tests this |
| Batching | padded micro-batches of 1 sequence | packed 4,096-token rows | none if flash-attn varlen is correct (`env_check.py` check 3) |

Both use one-step-stale rollouts, group-std advantages, k3 KL at β 0.01, and the same
verifiers.

## 5. Memory: why the hardware profiles look the way they do

OLMo-2-0425-1B has 1.485 B parameters (16 layers × 67.1 M + two untied 100,352 × 2,048
embeddings). DeepSpeed bf16 training with fp32 gradient accumulation stores per parameter:
2 B bf16 weights + 4 B fp32 grads + 4 B fp32 master weights + 8 B Adam moments = 18 B.

| Learner layout | Per-GPU model state | + reference policy (bf16) | Fits a 32 GB 5090? |
|---|---|---|---|
| 1 GPU, everything on GPU | 26.7 GB | 3.0 GB | no: ~30 GB before activations, logits (4,096 × 100k vocab in fp32 = 1.6 GB) and CUDA context |
| 2 GPUs, ZeRO-2 | 3.0 + (6 + 6 + 12) / 2 = 15 GB | 3.0 GB | yes, ~18 GB + activations |
| 1 GPU, Adam state on CPU | 3.0 + 6.0 = 9 GB | 3.0 GB | yes, but needs ~24 GB pinned host RAM and the offload patch |

vLLM needs 3 GB of weights; the rest of its share is KV cache. OLMo-2-1B uses full
multi-head attention, so the cache costs 16 layers × 2 × 2,048 × 2 B = 128 KiB per token,
about 0.16 GB for one 1,250-token rollout. The 4090's 48 GB holds roughly 250 such rollouts
at once (more with shared few-shot prefixes), a 5090 about 150.

**Recommended profile (`3gpu_2x5090_4090`)**: two 5090 learners, vLLM on the 4090.
**Fallback (`2x5090_offload`)**: if the 4090 is not in the same machine.

## 6. Time estimates (back-of-envelope; replace with run e2b's measurements)

Assumptions to check: stage-1 prompts average ~560 tokens (8-shot GSM8K and 4-shot MATH
prompts are ~900; IF prompts ~200), responses ~300 tokens, so ~660 k tokens per step.

* **Learner.** Per token: forward + backward with recomputation (8 N), reference forward
  (2 N), old-log-prob forward (2 N) = 12 N ≈ 1.6 × 10¹⁰ FLOPs with N ≈ 1.3 B non-embedding
  parameters. Per step ≈ 1.0 × 10¹⁶ FLOPs. At ~80 achieved TFLOPS per 5090 that is ~65 s on
  two cards before zero-variance filtering, which typically removes a third to a half.
* **Generation.** ~230 k new tokens per step at ~5–8 k tokens/s on the 4090 ≈ 30–45 s, plus a
  long tail when one rollout runs to 2,048 tokens.
* **Step time** ≈ max(learner, generation) + ~1–2 s weight sync, since the two overlap.

| Run | Profile | Estimated time |
|---|---|---|
| e3, stage 1, 400 steps | 3-GPU | 5–10 h |
| e3, stage 1, 400 steps | 2 × 5090 + offload | 12–18 h |
| e4, stage 2, 400 steps (~1.5× tokens per step) | 3-GPU | 8–15 h |
| full stage, 2,604 steps | 3-GPU | 1.5–3 days per stage |

Record the measured values here after run e2b:

| Profile | gen s/step | train s/step | sync s | step s | tokens/step |
|---|---|---|---|---|---|
| 3gpu_2x5090_4090 | | | | | |
| 2x5090_offload | | | | | |

## 7. Data and verifiers (where reward hacking could hide)

| Source | Prompts | Prompt format | Verifier (`ground_truth_utils.py`) |
|---|---|---|---|
| GSM8K | 7,473 | 8-shot CoT exemplars + question | last number in the response, commas stripped, string-equal to the label |
| MATH | 7,500 (in both stages) | 4-shot Minerva exemplars + problem | lenient: tries `\boxed{}`, then Minerva "final answer is", then the last `$…$`, then the whole response; accepts any match under two equivalence functions |
| IF constraints | 14,973 | Tulu-2 SFT prompt + an IFEval-style constraint | `ifeval_old`: the constraint's checker function on the response |

Things worth watching in the logs: the GSM8K verifier rewards *any* response whose last
number matches, so a policy can learn to end with a bare number; the MATH fallback to "the
whole response" lets short answers pass; IF constraints like "answer in under N words"
interact with the truncation penalty. The eval benchmarks use the same few-shot formats
as training, which is part of why RLVR moves GSM8K and MATH so much.
