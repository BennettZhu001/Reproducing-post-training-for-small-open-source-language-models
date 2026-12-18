#!/usr/bin/env bash
# Launch GRPO RL-Zero on Qwen3-1.7B-Base with verl 0.10.0.
#
#   PROFILE=smoke  same GPUs as repro, 3 tiny iterations, ~20 min. Run this first: it exercises
#                  every stage (vLLM rollout, reward, FSDP update over NCCL, validation, checkpoint
#                  save). On the 4090 alone: PROFILE=smoke N_GPUS=1 CUDA_VISIBLE_DEVICES=2.
#                  (One 32 GB card is too small: unsharded fp32 params+grads+Adam are 27.5 GB.)
#   PROFILE=repro  the paper's setting on 2x RTX 5090: 42 iterations, estimated 9-12 h.
#
# Required env: MODEL_DIR (from scripts/prepare_model.py), DATA_DIR (from data/prepare_data.py).
# Optional env: CKPT_ROOT, EXP_NAME, GRADER=lighteval|math_verify|union, VAL_SET=paper|lite,
#               N_GPUS, CUDA_VISIBLE_DEVICES.
# Extra arguments are passed to verl as Hydra overrides, e.g.
#   bash scripts/train.sh actor_rollout_ref.actor.optim.lr=1e-6
#   bash scripts/train.sh --cfg job          # print the resolved config and exit
set -euo pipefail

BUILD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL_DIR:?set MODEL_DIR to the local Qwen3-1.7B-Base copy made by scripts/prepare_model.py}"
: "${DATA_DIR:?set DATA_DIR to the folder written by data/prepare_data.py}"
PROFILE=${PROFILE:-repro}
GRADER=${GRADER:-lighteval}
VAL_SET=${VAL_SET:-paper}
CKPT_ROOT=${CKPT_ROOT:-$HOME/ckpts/builds-03}

# GPU indices follow nvidia-smi order. Training uses the two 5090s; keep the 4090 for eval.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# GeForce cards have no peer-to-peer over PCIe; tell NCCL up front instead of letting it probe.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export TOKENIZERS_PARALLELISM=false

E="$DATA_DIR/eval"
case "$VAL_SET" in
  # the paper's six benchmarks (1,546 problems x 8 samples, ~10 min per validation on 2x 5090)
  paper) VAL_FILES="['$E/math500.parquet','$E/aime24.parquet','$E/aime25.parquet','$E/amc23.parquet','$E/minerva.parquet','$E/olympiadbench.parquet']" ;;
  # cheaper curves: MATH500 + AIME24/25 + AMC23 (600 problems)
  lite)  VAL_FILES="['$E/math500.parquet','$E/aime24.parquet','$E/aime25.parquet','$E/amc23.parquet']" ;;
  *) echo "VAL_SET must be paper or lite" >&2; exit 1 ;;
esac

case "$PROFILE" in
  repro)
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
    N_GPUS=${N_GPUS:-2}
    PROFILE_ARGS=()
    ;;
  smoke)
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
    N_GPUS=${N_GPUS:-2}
    VAL_FILES="['$E/math500.parquet']"
    PROFILE_ARGS=(
      data.train_batch_size=32
      data.max_response_length=1024
      data.val_max_samples=64
      actor_rollout_ref.actor.ppo_mini_batch_size=16
      actor_rollout_ref.actor.optim.lr_warmup_steps=0
      actor_rollout_ref.rollout.gpu_memory_utilization=0.6
      actor_rollout_ref.rollout.val_kwargs.n=2
      trainer.total_training_steps=3
      trainer.test_freq=3
      trainer.save_freq=3
    )
    ;;
  *) echo "PROFILE must be smoke or repro" >&2; exit 1 ;;
esac

EXP_NAME=${EXP_NAME:-grpo-math-${PROFILE}-${GRADER}-$(date +%Y%m%d-%H%M)}
OUT_DIR="$CKPT_ROOT/$EXP_NAME"
if [[ -n "${WANDB_API_KEY:-}" ]]; then LOGGER="['console','wandb','tensorboard']"; else LOGGER="['console','tensorboard']"; fi
export TENSORBOARD_DIR="$OUT_DIR/tensorboard"
mkdir -p "$OUT_DIR"

cd "$BUILD_DIR"
set -x
python3 -m verl.trainer.main_ppo \
  --config-path="$BUILD_DIR/configs" \
  --config-name=grpo_math_qwen3_1p7b \
  actor_rollout_ref.model.path="$MODEL_DIR" \
  data.train_files="['$DATA_DIR/train/math_train.parquet']" \
  data.val_files="$VAL_FILES" \
  reward.custom_reward_function.path="$BUILD_DIR/reward/math_reward.py" \
  reward.custom_reward_function.reward_kwargs.grader="$GRADER" \
  trainer.n_gpus_per_node="$N_GPUS" \
  trainer.experiment_name="$EXP_NAME" \
  trainer.default_local_dir="$OUT_DIR/checkpoints" \
  trainer.rollout_data_dir="$OUT_DIR/rollouts" \
  trainer.validation_data_dir="$OUT_DIR/validation" \
  trainer.logger="$LOGGER" \
  "${PROFILE_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$OUT_DIR/train.log"
