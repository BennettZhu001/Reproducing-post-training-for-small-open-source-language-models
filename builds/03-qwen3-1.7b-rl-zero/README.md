# Build 03: reproduce GRPO RL-Zero on Qwen3-1.7B-Base

Train Qwen3-1.7B-Base with GRPO straight from the base checkpoint (no SFT) on the 7,500 MATH
training problems, and match the GRPO baseline of *No Prompt Left Behind* (Le et al., ICLR 2026):
**MATH500 Acc@8 69.1, six-benchmark average Acc@8 31.1**. Only the weights are open; the recipe
is the paper's, run with verl 0.10.0 on 2x RTX 5090, with the RTX 4090 48 GB doing evaluation.

[RECIPE.md](RECIPE.md) has the full recipe card: why this paper, the paper → verl key mapping,
the targets with error bars, the seven gaps the paper leaves open and how we filled them, the
memory and time budget, and what the training curves should look like.

**Status:** configs and scripts are ready and unit-tested on CPU; nothing has been run on GPUs yet.

## Layout

```
configs/grpo_math_qwen3_1p7b.yaml   the recipe as a verl Hydra config, every value tagged [paper]/[assumed]/[hw]
reward/math_reward.py               binary reward; logs both graders (lighteval string match, Math-Verify)
data/prepare_data.py                MATH train + 6 eval sets → verl parquet, with a train/eval overlap check
scripts/setup_env.sh                Python 3.12 venv: torch 2.14 (CUDA 13), vLLM 0.34.0, verl 0.10.0
scripts/check_env.py                GPUs, kernels, versions, host RAM
scripts/prepare_model.py            local model copy; pins the chat template and the <|im_end|> stop token
scripts/check_config.py             fails on any config key verl 0.10.0 does not know
scripts/train.sh                    PROFILE=smoke (~20 min) or PROFILE=repro (2x 5090, ~10-12 h)
scripts/eval.sh, eval/eval_math.py  paper-protocol eval with vLLM: Acc@8, unbiased pass@k, verl best@8, CIs
eval/summarize.py, eval/targets.json  results vs the paper, plus the pass/fail check
tests/                              CPU unit tests for metrics, graders, data cleaning
```

## GPU roles

| GPU | Role |
|---|---|
| RTX 5090 #0, #1 | training: FSDP over both cards, one vLLM rollout engine per card |
| RTX 4090 48 GB | evaluation (`scripts/eval.sh`), plus single-card smoke tests when the 5090s are busy |

GPU numbers follow `nvidia-smi` (the scripts set `CUDA_DEVICE_ORDER=PCI_BUS_ID`). If your 5090s
are not 0 and 1, set `CUDA_VISIBLE_DEVICES` for `train.sh` and `eval.sh`.

## Runbook

All commands run from this folder.

```bash
# 0. environment (once), then check the machine
bash scripts/setup_env.sh && source ~/venvs/verl-0.10/bin/activate
python scripts/check_env.py

# 1. model and data (once)
export MODEL_DIR=~/models/qwen3-1.7b-base DATA_DIR=~/data/builds-03
python scripts/prepare_model.py --out-dir $MODEL_DIR
python data/prepare_data.py --out-dir $DATA_DIR      # prints row counts; check they say "ok"

# 2. static checks: config keys, then the resolved config without training
python scripts/check_config.py
bash scripts/train.sh --cfg job | less

# 3. smoke test on the 5090s, ~20 min: rollout, reward, FSDP update, validation, checkpoint save
PROFILE=smoke bash scripts/train.sh
#    or on the 4090 alone (one 32 GB card is too small for the unsharded 27.5 GB of fp32 state):
#    PROFILE=smoke N_GPUS=1 CUDA_VISIBLE_DEVICES=2 bash scripts/train.sh

# 4. base-model eval on the 4090 (can run while step 5 trains)
bash scripts/eval.sh base

# 5. the reproduction on the two 5090s
EXP_NAME=repro-v1 PROFILE=repro bash scripts/train.sh
#    after a crash, the same command resumes from the latest checkpoint (keep EXP_NAME the same)

# 6. evaluate the final checkpoint and compare with the paper
bash scripts/eval.sh ~/ckpts/builds-03/repro-v1/checkpoints/global_step_42 final
python eval/summarize.py results/base.json results/final.json > results/REPORT.md
```

Logs go to `~/ckpts/builds-03/<EXP_NAME>/` (`train.log`, TensorBoard, one JSONL of rollouts per
batch, validation generations). Set `WANDB_API_KEY` to also log to Weights & Biases.

**Done when** `eval/summarize.py` prints PASS on all four criteria (MATH500, OlympiadBench,
Minerva, six-benchmark average; see RECIPE.md §3), and `results/REPORT.md` plus the result JSONs
are committed. Per-sample files (`*.samples.jsonl`) stay local.

## Tests (no GPU needed)

```bash
pip install pytest math-verify pandas omegaconf datasets
python -m pytest tests -q                                    # inside the training env
VERL_SRC=/path/to/verl-0.10.0 python -m pytest tests -q      # anywhere else (no torch needed)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA out of memory during the update | `actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288` (memory only, same gradient) |
| CUDA out of memory when vLLM starts | `actor_rollout_ref.rollout.gpu_memory_utilization=0.6` |
| `flash_attn` missing or "no kernel image" | `+actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.model.use_remove_padding=false`. Both flags are needed: packing without varlen attention would let packed sequences attend to each other |
| `torch.compile` / Triton errors on the 5090 | `actor_rollout_ref.actor.use_torch_compile=false` |
| vLLM CUDA-graph capture fails | `actor_rollout_ref.rollout.enforce_eager=true` (slower rollout) |
| NCCL hangs at the first collective | `NCCL_P2P_DISABLE=1` is already set; also try `NCCL_IB_DISABLE=1` and check `nvidia-smi topo -m` |
| `torch.cuda.is_available()` is False | CUDA 13 wheels need driver ≥ 580 |

Pass any of these as extra arguments, e.g. `bash scripts/train.sh actor_rollout_ref.rollout.gpu_memory_utilization=0.6`.

## Hand-off to Build 04 (ablations)

This run is the control for the one-knob ablations at 1.7B. The knobs are already flags:
`GRADER` (verifier), `algorithm.adv_estimator` and `norm_adv_by_std_in_grpo` (Dr. GRPO-style
normalisation), `actor.loss_agg_mode` (token vs sequence), `actor.clip_ratio_high` (clip-higher on
or off), `actor.use_kl_loss` (KL), `algorithm.filter_groups.enable` (DAPO dynamic sampling, the
zero-variance groups RL-ZVP targets), and `algorithm.rollout_correction` (TIS for the vLLM/FSDP
mismatch). Keep the eval protocol fixed so the deltas are comparable.
