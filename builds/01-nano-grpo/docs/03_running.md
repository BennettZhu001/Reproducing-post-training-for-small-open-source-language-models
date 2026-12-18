# 03 · Running it on your machine

## Which machine does what

| machine | use it for |
|---|---|
| RTX 5090 #1 | the baseline run |
| RTX 5090 #2 and RTX 4090 48 GB | ablations or extra seeds, one run per GPU, in parallel |
| Mac Studio | reading code, running the unit tests. Not training: the code uses bf16 autocast only on CUDA (on Apple's MPS it would run in slow fp32), and vLLM needs CUDA |

Pin a run to one GPU with `CUDA_VISIBLE_DEVICES=0` (or 1, 2). Every run is single-GPU by design.

## 1. Install

```bash
cd builds/01-nano-grpo
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
pip install vllm==0.35.0          # optional: fast rollouts with --rollout_backend vllm
```

`requirements.txt` pins `torch==2.14.0` and `transformers==5.25.1`, the versions vLLM 0.35.0 requires and the ones the tests were run with. The PyPI torch 2.14.0 wheel installed as `2.14.0+cu130`, built for CUDA 13.0, which needs a recent NVIDIA driver (the 580 series or newer). Check the GPU is usable:

```bash
nvidia-smi                       # driver version, both 5090s visible
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

The architecture list should include `sm_120` (Blackwell consumer GPUs such as the 5090). If it does not, the wheel cannot drive the card. Upgrade the driver rather than the wheel.

## 2. Tests (any machine, ~10 s)

```bash
pytest
```

26 tests: rewards, advantages, the clipped loss, exact micro-batching, activation checkpointing, padding invariance, the KL-gradient fact, sampler = policy, the vLLM mismatch metric, and two end-to-end toy runs whose reward must climb. Run them after every change to the trainer.

## 3. Baseline accuracy (before any training)

```bash
python -m nano_grpo.evaluate                               # all 1319 test questions, HF backend
python -m nano_grpo.evaluate --rollout_backend vllm        # same, much faster
```

This is greedy decoding with the `\boxed{}` prompt and 512 new tokens. On the first 64 questions (400 new tokens, CPU) I measured 42.2%. Qwen reports 49.6% for this model, with its own evaluation setup.

## 4. A 5-step smoke run

```bash
python -m nano_grpo.train --num_steps 5 --eval_every 0 --final_eval_samples 64 --output_dir runs/smoke
```

Check three things in `runs/smoke/metrics.jsonl`: no out-of-memory error, `mem/train_peak_gb` is close to the estimate from `python scripts/memory_budget.py`, and `time/step` × 300 is a wall-clock time you are happy with. If it is too slow, add `--rollout_backend vllm`.

## 5. The baseline run

```bash
python -m nano_grpo.train --output_dir runs/baseline                          # HF rollouts
python -m nano_grpo.train --output_dir runs/baseline --rollout_backend vllm   # vLLM rollouts
python scripts/plot_metrics.py runs/baseline                                  # -> runs/baseline/curves.png
```

Defaults: 300 steps × 16 questions × 8 samples (≈ 4,800 questions ≈ 0.64 epochs of GSM8K train), lr 2e-6 with 10 warm-up steps, on-policy (one optimizer step per batch), token-level loss, std-normalised advantages, no KL, eval on 500 test questions every 50 steps and on all 1319 at the end. Outputs in `runs/baseline/`:

| file | contents |
|---|---|
| `metrics.jsonl` | one line per step (and per eval) |
| `samples.jsonl` | 4 completions every 10 steps. **Read these.** They are the fastest way to catch a broken reward or a degenerate policy |
| `config.json` | every flag of the run |
| `final/` | the trained model (Hugging Face format), loadable with `--model_name runs/baseline/final` |

Add `--wandb_project nano-grpo` to also log to Weights & Biases.

## 6. Ablations: one knob at a time

Each row changes exactly one thing from the baseline, so a difference in curves is caused by that thing (up to seed noise). RL curves are noisy: before trusting a difference, run 2–3 seeds (`--seed 1`, `--seed 2`). You have three GPUs.

| name | flags | isolates | what theory predicts (docs/01) |
|---|---|---|---|
| no-std | `--adv_std_norm false` | difficulty weighting (§3) | less weight on nearly-always/never-solved questions |
| seq-agg | `--loss_agg seq` | length bias (§6) | wrong answers drift longer |
| const-agg | `--loss_agg constant` | global loss scale (§6) | almost identical to baseline, because Adam cancels a global scale |
| kl | `--beta 0.04` | KL anchor (§5) | slower gain, smaller `entropy` drop, `kl` stays small |
| off-policy | `--ppo_epochs 2 --minibatches 2` | sample reuse + clipping (§4) | 4 optimizer steps per batch; `clipfrac` > 0 |
| clip-higher | off-policy flags + `--clip_eps_high 0.28` | asymmetric clip (§4) | slower entropy decline than off-policy |
| G=4 | `--group_size 4 --prompts_per_step 32` | group size at a fixed 128 rollouts (§2) | noisier baseline, more `frac_zero_std` |
| G=16 | `--group_size 16 --prompts_per_step 8` | | better baseline, fewer distinct questions |
| xml | `--prompt_style xml` | unreachable reward (§2) | `frac_zero_std` = 1, no learning at all |
| lr | `--lr 1e-6`, `--lr 5e-6` | step size | faster gain vs earlier entropy collapse |
| Qwen3 | `--model_name Qwen/Qwen3-0.6B` | a second model | thinking disabled by default (`--enable_thinking false`) |

`python scripts/plot_metrics.py runs/baseline runs/no-std runs/seq-agg -o compare.png` overlays runs.

## 7. When something goes wrong

| symptom | likely cause | what to do |
|---|---|---|
| `CUDA out of memory` in the update | logits of a big micro-batch | `--micro_batch_size 4` (or 2); keep `--gradient_checkpointing true` |
| OOM while vLLM starts | its pool + the trainer do not fit | `--vllm_gpu_memory_utilization 0.25` |
| vLLM import or kernel error on the 5090 | wheel/driver mismatch | `--rollout_backend hf`, then debug vLLM separately |
| `FloatingPointError: non-finite loss` | NaN somewhere in the forward | rerun the tests; check `samples.jsonl` for empty completions |
| reward flat, `frac_zero_std` ≈ 1 | reward unreachable or parser broken | read `samples.jsonl`; run `gsm8k_reward` on a few completions by hand |
| reward falls steadily | sign or log-prob alignment bug | `pytest tests/test_learning.py`; is `clipfrac` 0 when on-policy? |
| `len` and `truncated` climb | length bias or too-high lr | compare with `--loss_agg token`; lower `--lr` |
| `entropy` collapses within ~20 steps | lr too high | lower `--lr`; try clip-higher |
