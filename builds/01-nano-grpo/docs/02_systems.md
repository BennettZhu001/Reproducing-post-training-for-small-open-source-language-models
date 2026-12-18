# 02 · Systems: what the GPU is doing, and why the code looks the way it does

This note is for someone who knows the math cold and has never had to think about GPU memory. Each section starts with the idea in one sentence, then works it out with real numbers for our setup:

* **Model:** Qwen2.5-0.5B-Instruct. 494.0M parameters (136.1M of them the embedding matrix, shared with the output layer), 24 layers, hidden size 896, MLP width 4864, 14 query heads but only 2 key/value heads of size 64, vocabulary 151,936.
* **GPU:** one RTX 5090. 32 GB of memory, about 1.8 TB/s memory bandwidth (NVIDIA's spec).

The numbers come from [`scripts/memory_budget.py`](../scripts/memory_budget.py), which prints every formula. Run it with your own flags and compare it with what the trainer measures (`mem/train_peak_gb` in `metrics.jsonl`).

---

## 0. Three numbers describe a GPU

1. **Capacity (32 GB).** Weights, optimizer state, activations, KV cache and vLLM's pool must fit *at the same time*. Running out is an immediate crash (OOM), not a slowdown.
2. **Bandwidth (~1.8 TB/s).** How fast bytes move from that memory to the compute units.
3. **Compute (hundreds of TFLOPS for bf16 matrix multiplies on paper).** How fast the tensor cores multiply.

An operation is **compute-bound** if it does many FLOPs per byte it reads, and **memory-bound** if it does few. The balance point is compute ÷ bandwidth, of order 100 FLOPs per byte on a modern GPU.

* A training forward/backward on thousands of tokens reuses each weight for every token. It is compute-bound, which is good.
* Generating *one* next token for *one* sequence reads every weight (2 bytes in bf16) to do 2 FLOPs with it: about 1 FLOP/byte. It is badly memory-bound. Batch 128 sequences and the same weight read now serves 128 tokens. **Up to roughly the balance point, a bigger decode batch is almost free.** That is why we generate all $B\times G=128$ completions together.

## 1. Where the 32 GB go

`python scripts/memory_budget.py` for the default run (HF backend, micro-batch 8, prompts ≤256 tokens, completions ≤512):

```
-- persistent training state --
  fp32 master weights                    1.98 GB   4 B x params
  fp32 gradients                         1.98 GB   4 B x params
  Adam m and v (fp32)                    3.95 GB   2 x 4 B x params
  bf16 weight copies (autocast cache)    0.99 GB   2 B x params, during fwd/bwd only
-- one micro-batch: 8 seqs x 256+512 tokens --
  layer-boundary checkpoints             0.53 GB   L x tokens x h x 4 B (fp32 residual)
  one layer recomputed in backward       0.39 GB   tokens x 63 KB
  logits bf16 + fp32 copy                3.73 GB   completion tokens x V x (2 + 4) B
  logits gradient (backward)             2.49 GB   completion tokens x V x 4 B
-- generation: 128 sequences --
  KV cache (HF, bf16)                    1.21 GB   seqs x tokens x 2(K,V) x L x kv_dim x 2 B = 12.3 KB/token
estimated peak = state 8.9 + max(train 7.1, HF gen 1.2) + vLLM 0.0 = 16.0 GB of 32 GB
```

What each line means:

* **16 bytes per parameter before a single activation.** fp32 weights (4) + fp32 gradients (4) + Adam's two running moments (4 + 4). For 494M parameters that is 7.9 GB. This is why full fine-tuning a 7B model needs ~112 GB plus activations, and why LoRA (which only keeps gradients and Adam state for small adapter matrices) is popular.
* **Activations** are what autograd keeps from the forward pass to compute the backward pass. For this model it is about 63 KB per token per layer (the derivation is in `activation_bytes_per_token_per_layer`). Without gradient checkpointing that is 24 × 6,144 tokens × 63 KB ≈ 9.3 GB per micro-batch. With checkpointing, about 0.9 GB (§8).
* **Logits are the surprise.** One token's logit vector over 151,936 words is 0.6 MB in fp32. That is ten times the token's activations in one layer, and 40% of all 24 layers together. For a micro-batch of 8 × 512 completion tokens, bf16 logits (1.2 GB) + fp32 copy (2.5 GB) + their gradient (2.5 GB) ≈ 6.2 GB. With checkpointing on, logits are ~85% of activation memory. Hence three design choices in [`grpo.completion_logprobs`](../nano_grpo/grpo.py):
  * `logits_to_keep=C+1` projects only the completion positions through the output layer. The prompt's logits are never needed.
  * `micro_batch_size` is the main memory knob.
  * Big trainers fuse the output projection with the log-softmax and process it in chunks, so the full logit tensor never exists. That is exercise 4 below.
* **KV cache** (generation only): for each token, each layer keeps its key and value vectors so the next step need not recompute them: 2 × 24 layers × (2 heads × 64) × 2 bytes = 12.3 KB per token. Qwen shares 2 KV heads among 14 query heads (grouped-query attention). Without that sharing the cache would be 7× larger.
* **vLLM's pool** (if `--rollout_backend vllm`) is `vllm_gpu_memory_utilization × 32 GB`, 9.6 GB by default, fixed at start-up.

`mem/train_peak_gb` counts only PyTorch tensors. `nvidia-smi` also shows the CUDA context (~0.5–1 GB), vLLM's pool and the allocator's cached-but-free blocks. Expect it to read several GB higher.

## 2. Number formats, and why the weights stay in fp32

| format | exponent bits | mantissa bits | ≈ significant digits | range |
|---|---|---|---|---|
| fp32 | 8 | 23 | 7 | ~1e±38 |
| bf16 | 8 | 7 | 2–3 | same as fp32 |
| fp16 | 5 | 10 | 3 | ~6e-5 to 65504 |

bf16 keeps fp32's range, so nothing overflows, but it is very coarse. Measured on this machine (`torch 2.14`):

```
bf16 0.02 is stored as 0.02001953125
next bf16 above: 0.0201416015625   gap: 0.000122
bf16:  0.02 - 2e-6 == 0.02 ?  True
after 300 updates of -2e-6:  bf16 0.02001953125   fp32 0.0193998...
```

An Adam step moves each weight by about the learning rate, here 2e-6. Next to a typical weight of 0.02 the gap between bf16 numbers is 1.2e-4, so the update rounds back to the old value every time. **Train with bf16 weights at RL learning rates and nothing happens, silently.** Hence:

* **fp32 master weights.** `load_policy` loads with `dtype=torch.float32`, and the optimizer updates fp32 numbers.
* **bf16 compute.** `torch.autocast(dtype=bfloat16)` runs each matrix multiply on bf16 copies of the inputs, which is fast on tensor cores and halves activation memory. The copies of the weights are cached for the duration of the autocast block (the 1 GB line above).
* **fp32 for numerically delicate steps.** Log-softmax, the ratio $\exp(\log\pi-\log\pi_{\text{old}})$ and the loss sum stay in fp32. `completion_logprobs` upcasts logits explicitly before `logsumexp`.

## 3. The batch hierarchy

| level | flag | default | changes the algorithm? |
|---|---|---|---|
| questions per step $B$ | `--prompts_per_step` | 16 | yes |
| samples per question $G$ | `--group_size` | 8 | yes (baseline quality, zero-signal rate) |
| rollout batch | $B\cdot G$ | 128 sequences | yes |
| optimizer minibatch | rollout ÷ `--minibatches` | 128 | yes (number of optimizer steps per batch) |
| micro-batch | `--micro_batch_size` | 8 | **no**, memory and speed only |

`loss.backward()` *adds* into `.grad`, so running micro-batches one after another and stepping the optimizer once is the same as one big batch. It is the same only if each micro-batch loss is scaled by the *minibatch's* normaliser, which is what `sequence_weights` is for. `test_microbatching_is_exact` checks gradients agree at micro-batch sizes 6, 4 and 1.

## 4. Generation is the bottleneck

* **Prefill vs decode.** The prompt is processed in one parallel pass (prefill: compute-bound, fast). Then completion tokens come one step at a time (decode). Each decode step must read all weights plus each sequence's KV cache. 512 new tokens means 512 *sequential* steps however big the GPU is.
* **Lower bound.** One decode step reads ~1 GB of bf16 weights. At 1.8 TB/s that is ~0.55 ms, so 512 steps take ~0.3 s plus KV-cache reads. Real HF `generate` is much slower than this bound. Each step runs Python code and launches hundreds of small GPU kernels (24 layers × a dozen-plus operations), and the GPU idles between launches. Finished sequences also keep computing on padding until the longest one is done.
* **What vLLM changes:**
  1. *Continuous batching:* finished sequences leave the batch at once.
  2. *PagedAttention:* the KV cache lives in fixed-size blocks, so there is no padding and no fragmentation.
  3. *CUDA graphs:* a whole decode step is recorded once and replayed with one launch, which removes most of the Python and launch overhead.
  4. *Prefix caching:* the $G$ samples of a question share the prompt's KV cache, so the prompt is prefilled once instead of $G$ times.
  5. Fused attention and sampling kernels.
* **Why training is comparatively cheap.** One update processes ~128 × 600 ≈ 77k tokens. At ~6 FLOPs per parameter per token that is ≈ 2.3e14 FLOPs, plus a third more for checkpointing recompute. At realistic utilisation that is seconds. Generation's 512 sequential steps cannot be parallelised away. Check the split in your logs: `time/rollout` vs `time/update`, and `gen_tokens_per_s`.

## 5. Colocating vLLM in the trainer process

[`rollout.VLLMEngine`](../nano_grpo/rollout.py), line by line:

* `VLLM_ENABLE_V1_MULTIPROCESSING=0`: vLLM normally runs its engine in a child process. In-process, its `nn.Module` is an ordinary Python object we can write weights into, GPU to GPU, without serialising anything.
* `distributed_executor_backend="external_launcher"` plus `RANK=0, WORLD_SIZE=1, ...`: tells vLLM that we own the process and its (one-GPU) process group.
* `gpu_memory_utilization=0.3`: vLLM's share of the GPU for its bf16 weights, KV cache and CUDA graphs. Too high and the trainer runs out of memory. Too low and the KV cache cannot hold 128 sequences, so vLLM pauses and recomputes some of them, which is slower but still correct.
* `generation_config="vllm"`: use neutral sampling defaults rather than the ones in the model's `generation_config.json` (§7).
* `enable_extensible_kv_cache=False`: vLLM ≥ 0.34 would otherwise size its cache to all memory free after warm-up, which leaves nothing for the trainer.
* **Weight sync** (`sync_weights`, after every optimizer step): cast each fp32 parameter to bf16 and hand it to vLLM's `load_weights`. vLLM fuses q/k/v and gate/up into single matrices internally, which is why we pass Hugging Face parameter names and let it map them. Then `reset_prefix_cache()`. The cached prompt KV blocks were computed with the *old* weights, and reusing them would quietly mix two policies.
* **Not used here:** sleep mode (vLLM releasing its memory while the trainer runs; matters for 7B+, not 0.5B), and the NCCL/IPC weight-transfer engines for trainer and inference in separate processes. Those are what verl-scale systems use, and later Build threads meet them.

This path follows TRL 1.20's colocate mode against vLLM 0.35. My sandbox has no GPU, so **it is the least-tested part of this repo**. If it breaks, `--rollout_backend hf` always works.

## 6. Training–inference mismatch

Even with identical weights, vLLM's kernels (different matmul tiling, attention implementation, fused sampler) produce slightly different log-probabilities than the training forward pass. "On-policy" vLLM samples are therefore slightly off-policy for the trainer. The trainer logs:

* `mismatch_kl`: the mean over tokens of $\log\pi_{\text{vLLM}} - \log\pi_{\text{train}}$, a Monte-Carlo estimate of the per-token $\mathrm{KL}(\pi_{\text{vLLM}}\,\|\,\pi_{\text{train}})$.
* `mismatch_abs`: the mean absolute difference.

With the HF backend, sampler and trainer are the same model. `test_generation_logprobs_equal_training_logprobs` shows they agree to 1e-4 (fp32, CPU). On GPU under bf16 autocast, expect small differences between incremental (KV-cache) and full-sequence computation.

The standard fix when the mismatch matters is truncated importance sampling (TIS): multiply each token's loss by $\min(\pi_{\text{train}}/\pi_{\text{vLLM}},\,C)$. See Yao et al. 2025 in the references. It is exercise 5.

## 7. Padding, positions, EOS, and two silent traps

* **Padding layout.** Prompts are left-padded and completions right-padded, so in `cat(prompt, completion)` completion token $t$ sits at column $P+t$ in every row. That is what makes `logits_to_keep=C+1` and the `[:, -C:]` slice correct for the whole batch at once. `_trim` drops all-padding columns per micro-batch for speed.
* **Position ids** are `cumsum(attention_mask) - 1`, so every sequence starts at position 0 whatever its padding, exactly as `generate()` did. RoPE only depends on relative positions, so a constant offset would not change attention anyway. We pass them explicitly to remove any doubt. `test_padding_does_not_change_logprobs` checks that a completion's log-probs do not depend on its batch-mates.
* **EOS.** Qwen2.5-Instruct ends a turn with `<|im_end|>` (151645). Its `generation_config.json` also lists `<|endoftext|>` (151643), which is also the pad token. We keep tokens up to and including the first of either. The EOS token is trained on, because the model must learn when to stop. Everything after it is masked.
* **Truncated completions** (no EOS within `max_new_tokens`) get no final answer, so reward 0. They are still trained on, with a negative advantage if a sibling succeeded. DAPO masks them out instead ("overlong filtering"), which is exercise 6.
* **Trap 1: the model's sampling defaults.** Qwen2.5-0.5B-Instruct ships `temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1`. Transformers fills in **any sampling knob you leave unset** from that file. Sampling from that truncated, penalised distribution while differentiating the plain softmax makes every "on-policy" update off-policy, with no error message. `make_generation_config` sets every knob explicitly. `test_sampler_matches_policy` gives a tiny model a Qwen-like `generation_config.json` and checks the sampler's scores equal `logits / T`.
* **Trap 2: the prompt format.** The model is prompted through its own chat template (`build_prompts`). Even then, a format the model never produces is a reward it never gets (see [01](01_algorithm.md) §2 and the XML result in [04](04_expected_results.md)).

## 8. Gradient checkpointing

Normally autograd keeps every intermediate tensor of every layer. With checkpointing it keeps only each layer's *input*, and during backward re-runs that layer's forward to regenerate the rest. The cost is one extra forward pass. Forward is about a third of forward + backward, so training compute rises by about a third. The benefit is that activation memory drops from 24 layers × 63 KB per token to 24 × 3.6 KB per token (one fp32 hidden vector) plus one layer's worth: 9.3 GB → 0.9 GB at micro-batch 8.

Generation is unaffected. `HFEngine.generate` switches the model to eval mode, which disables checkpointing, because it cannot be combined with the KV cache.

## 9. Exercises, in order of difficulty

1. **Predict, then measure.** For `--micro_batch_size` 2, 8 and 16, with and without `--gradient_checkpointing`, write down `memory_budget.py`'s estimate, run 3 steps, and compare with `mem/train_peak_gb`. Explain the biggest miss.
2. **HF vs vLLM.** Run 20 steps of each backend. Compare `time/rollout`, `gen_tokens_per_s` and `mismatch_kl`.
3. **Profile one step** with `torch.profiler` and find the top 5 kernels by time in rollout and in update.
4. **Chunked log-probs.** Compute `completion_logprobs` in row chunks, each wrapped in `torch.utils.checkpoint` together with the output projection, so the full `[B, C, V]` logits never exist. Measure the memory saved and the time lost.
5. **TIS.** Add a `--tis_cap` flag that multiplies the per-token loss by `min(exp(logp_train - logp_vllm), cap)` and compare with the baseline.
6. **Overlong filtering.** Add a flag that zeroes the loss of truncated completions and compare `truncated` and `len` curves.

## References

* vLLM: Kwon et al. 2023, [PagedAttention](https://arxiv.org/abs/2309.06180)
* Gradient checkpointing: Chen et al. 2016, [arXiv:1604.06174](https://arxiv.org/abs/1604.06174)
* Mixed precision training: Micikevicius et al. 2017, [arXiv:1710.03740](https://arxiv.org/abs/1710.03740)
* Activation memory accounting: Korthikanti et al. 2022, [arXiv:2205.05198](https://arxiv.org/abs/2205.05198)
* Training–inference mismatch and TIS: Yao et al. 2025, [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)
* TRL colocate mode: [No GPU left behind](https://huggingface.co/blog/vllm-colocate)
