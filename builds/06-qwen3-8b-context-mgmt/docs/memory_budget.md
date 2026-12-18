# Memory budget: Qwen3-8B LoRA multi-turn RL on 2x RTX 5090

This is the plan the configs are built from. Every number comes from
`ctxmgmt/budget.py` (run `python -m ctxmgmt.budget`), and `python -m ctxmgmt.arms check <arm>`
recomputes it from the exact Hydra settings a run will use. The numbers are first-principles
estimates. Day 0 replaces the three overhead constants with measurements (last section).

## 1. The setup being budgeted

verl runs "colocated": both 5090s alternate between two phases every RL step.

| phase | what is on each GPU | what is in host RAM |
|---|---|---|
| R: rollout | vLLM (TP=2): half the bf16 weights, the LoRA adapter, the KV cache | FSDP shards and LoRA optimizer (offloaded) |
| T: training | FSDP shards (bf16), gathered layers, LoRA master weights + Adam, activations, logits | vLLM weights (sleep mode) |

The 4090 48GB is not part of this job: it runs the continual pilot and zero-shot evals. The
Mac Studio serves the retriever and the judge (see the README for roles).

Model facts used (Qwen3-8B `config.json`): 36 layers, hidden 4096, MLP 12288, 32 query heads,
8 KV heads of dim 128, vocab 151,936, untied embeddings, 8.19B parameters.

## 2. Phase T: training peak per GPU (default config)

| component | GiB | formula | why it is there |
|---|---:|---|---|
| base_shard | 7.63 | 8.19B x 2 bytes / 2 GPUs | frozen base, bf16, FSDP-sharded |
| gathered_root | 1.16 | (embed + LM head) x 2 bytes x (1 - 1/2) | FSDP's root unit stays gathered through forward and backward |
| gathered_layers | 0.36 | 2 layers x 193M x 2 bytes x 1/2 | the layer computing plus the one prefetched |
| lora_state | 0.65 | 87.3M x 16 bytes / 2 | rank-32 adapters on all 7 linears: fp32 weight, grad, Adam m and v |
| activations_saved | 4.50 | 16,384 tokens x 36 layers x 4096 x 2 bytes | gradient checkpointing keeps one hidden state per layer |
| activations_recompute | 4.62 | 16,384 x 151.5 KB x 2 | one layer's q/k/v, attention output, SwiGLU intermediates, and their grads during backward |
| logits | 2.90 | 2,048-token chunk x 151,936 x 10 bytes | fused log-prob kernel: bf16 logits + fp32 log-softmax + fp32 grad, one chunk at a time |
| overhead | 1.50 | assumed | CUDA context, NCCL buffers, allocator slack |
| **total** | **23.3** | | limit used: 95% of 31.84 GiB = 30.2 GiB |

The micro-batch is `ppo_max_token_len_per_gpu = 16384`, so one full-length segment always fits.

## 3. Phase R: rollout memory and KV capacity per GPU

| component | GiB | formula |
|---|---:|---|
| vLLM budget | 25.47 | `gpu_memory_utilization` 0.80 x 31.84 |
| weights | 7.63 | 16.4 GB bf16 / TP 2 |
| LoRA adapter | 0.16 | 87.3M x 2 bytes |
| activations | 0.31 | one 8,192-token prefill chunk |
| overhead | 1.50 | CUDA graphs, sampler, context (assumed) |
| **KV pool** | **15.9** | what is left |
| outside vLLM | 6.4 | the 20% vLLM may not touch: the training process's CUDA context lives here |

KV per token: 2 (K, V) x 36 layers x 8 heads x 128 x 2 bytes = **144 KiB** for the whole model,
72 KiB per GPU at TP=2. So the pool holds 225k tokens: **14 trajectories at the full 16,384-token
budget**, about 26 at the average live context (55% of the budget). A step's 64 trajectories
go through vLLM in 3 to 5 waves.

## 4. One knob at a time

Each row changes one setting against the baseline above. This is the table to read when a run
dies with OOM: it says which line of `configs/train_home_lora.yaml` paid for what.

| change (one knob) | train peak GiB | fits | KV pool GiB | trajs @budget | step min | host RAM GiB |
|---|---:|:-:|---:|---:|---:|---:|
| baseline | 23.3 (+0.0) | yes | 15.9 | 14.1 | 14.1 | 48 |
| unfused logits (use_fused_kernels=False) | 43.6 (+20.3) | **NO** | 15.9 | 14.1 | 14.1 | 48 |
| no gradient checkpointing | 97.4 (+74.1) | **NO** | 15.9 | 14.1 | 12.6 | 48 |
| fp32 base weights (verl actor default) | 30.9 (+7.6) | **NO** | 15.9 | 14.1 | 14.1 | 63 |
| LoRA rank 8 | 22.8 (-0.5) | yes | 16.0 | 14.2 | 14.1 | 47 |
| LoRA rank 128 | 25.3 (+2.0) | yes | 15.4 | 13.7 | 14.2 | 52 |
| micro-batch 32k tokens | 32.4 (+9.1) | **NO** | 15.9 | 14.1 | 14.1 | 48 |
| Ulysses SP=2, micro-batch 32k | 23.3 (+0.0) | yes | 15.9 | 14.1 | 14.1 | 48 |
| vLLM TP=1 (two replicas) | 23.3 (+0.0) | yes | 7.9 | 3.5 | 17.2 | 48 |
| gpu_memory_utilization 0.70 | 23.3 (+0.0) | yes | 12.7 | 11.3 | 14.6 | 48 |
| context budget 8k | 23.3 (+0.0) | yes | 15.9 | 28.2 | 7.8 | 48 |
| context budget 32k | 32.4 (+9.1) | **NO** | 15.9 | 7.1 | 30.1 | 48 |
| KL on (reference pass) | 23.3 (+0.0) | yes | 15.9 | 14.1 | 16.1 | 48 |
| no param offload | 23.3 (+0.0) | **NO** | 15.9 | 14.1 | 14.1 | 33 |

How to read it:

- **Logits are the hidden giant.** A full `[16384 x 151936]` logit tensor with its fp32
  log-softmax and gradient is 23 GiB, more than the model. The fused kernel computes log-probs
  chunk by chunk and never builds it. This is the single most important line in the config.
- **Gradient checkpointing is not optional** at 16k tokens: storing every layer's
  intermediates costs 5.4 MB per token.
- **verl loads the actor in fp32 by default.** With LoRA the base is frozen, so bf16 storage is
  free accuracy-wise and saves 7.6 GiB per GPU. The LoRA weights should still be fp32 (PEFT
  up-casts adapters by default) so that 1e-5-sized updates are not rounded away by bf16's
  8-bit mantissa; check `lora_A` dtypes in the smoke run. `00_preflight.sh` checks that the
  `model_dtype` key exists in FoldAgent's verl.
- **LoRA rank barely matters for memory** (0.5 to 2 GiB), so rank is a learning question, not a
  memory one. Thinking Machines found rank 1 already matches full fine-tuning for RL; 32 is a
  safe default and rank is a cheap ablation.
- **Longer micro-batches need sequence parallelism.** Ulysses SP=2 splits a 32k segment across
  the two cards at the cost of all-to-all traffic over PCIe.
- **TP=2 beats two TP=1 replicas** for this workload: splitting the weights frees 7.6 GiB per
  GPU for KV, so capacity goes from 3.5 to 14 full-length trajectories.
- **No param offload breaks rollout**, not training: the FSDP shards would sit in the 20% that
  vLLM leaves free, and 8.3 GiB does not fit in 6.4.
- **KL costs time, not memory**: with LoRA the reference model is the same network with the
  adapter switched off, so the only cost is one more forward pass (+2 min per step).

## 5. Why 8B is the home ceiling at a 16k budget

| model | params (B) | LoRA (M) | KV KiB/token (whole model) | train peak GiB | KV pool GiB | trajs @budget | step min | fits |
|---|---:|---:|---:|---:|---:|---:|---:|:-:|
| Qwen3-4B | 4.0 | 66 | 144 | 15.6 | 19.9 | 17.7 | 9.7 | yes |
| Qwen3-8B | 8.2 | 87 | 144 | 23.3 | 15.9 | 14.1 | 14.1 | yes |
| Qwen3.5-9B | 9.6 | 80 | 32 | 26.9 | 14.6 | 53.4 | 10.0 | yes |
| Qwen3-14B | 14.8 | 128 | 160 | 33.7 | 9.6 | 7.6 | 25.2 | **NO** |

Qwen3-14B would need SP=2 to train and would hold only 7.6 full-length trajectories, so a step
takes 25 minutes: possible for a single-turn scale point (the roadmap's optional 14B QLoRA run),
too slow for a multi-arm agent study.

Qwen3.5-9B is the interesting row. Only 8 of its 32 layers use full attention (4 KV heads of
dim 256), and the other 24 are Gated DeltaNet layers with a fixed-size state (about 50 MB per
sequence, independent of length). Its KV cost is 32 KiB per token, 4.5x less than Qwen3-8B, so
the same GPUs hold 53 full-length trajectories. The costs are a larger vocabulary (248k, so
bigger logit chunks and embeddings) and younger tooling (vLLM and transformers from main, a
vision tower that must be loaded and frozen). That is the decision card in the thread.

## 6. Where the time goes, and why context management also buys speed

Estimated step (64 trajectories): rollout 5.8 min + training 8.3 min = **14 min**, so a 60-step
run is about 14 hours.

Decoding at long context is limited by memory bandwidth, and at 16k the KV cache, not the
weights, is most of what each decode step reads: with 26 live trajectories of ~9k tokens each
GPU reads 7.6 GiB of weights plus 15.9 GiB of KV per token generated. So:

- the 8k-budget row halves the step time,
- every token an arm removes from the live context (a summary, a fold, a masked observation)
  speeds up decoding for the rest of the trajectory.

Report wall-clock per step for each arm next to accuracy: an arm that ties on accuracy but runs
faster is a result.

Training time is compute: about 6 x 7.6B FLOPs per token (forward, recomputed forward, and the
activation gradient; a frozen base needs no weight gradient), plus attention, at an assumed 35%
of the 5090's 209.5 dense BF16 TFLOPS.

## 7. Host RAM

48 GiB in the default config: FSDP shards offloaded (16.4), vLLM weights while asleep (16.4),
LoRA optimizer (1.4), Ray object store and dataloader (~16). Add 16 GiB if you turn on
`model.use_shm`. A 64 GB machine works; 96 GB or more leaves room for the retriever if you ever
run it on the GPU box instead of the Mac.

## 8. The 4090 48GB as an evaluation server

`python -m ctxmgmt.budget --gpu rtx4090-48g --set tp=1 n_train_gpus=1 n_rollout_gpus=1 gpu_memory_utilization=0.9`:
Qwen3-8B bf16 takes 15.3 GiB, leaving a 25.7 GiB KV pool: 11 full-length trajectories at once,
about 330 generated tokens per second. A 150-question evaluation takes roughly 30 to 45 minutes.

## 9. Day 0 calibration (do this before trusting any number above)

Run a 2-step smoke training of E0 (`scripts/30_train_arm.sh e0_react trainer.total_training_steps=2 data.train_batch_size=2`) and read:

| measured | where | replaces |
|---|---|---|
| KV cache size in tokens | vLLM startup log, "GPU KV cache size: N tokens" | `vllm_overhead_gib` (solve for it) |
| training peak | verl metrics `perf/max_memory_allocated_gb` (or `torch.cuda.max_memory_allocated`) | `train_overhead_gib` and the activation estimate |
| rollout and update time per step | verl `timing_s/gen`, `timing_s/update_actor` | `bw_eff`, `mfu_train` |

Then rerun `python -m ctxmgmt.budget --set vllm_overhead_gib=... train_overhead_gib=... mfu_train=...`
and commit the calibrated values to the fit matrix. If the measured training peak exceeds the
estimate by more than 3 GiB, lower `ppo_max_token_len_per_gpu` to 12288 before anything else.
