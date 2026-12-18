#!/usr/bin/env bash
# Evaluate the base model or a verl checkpoint with the paper's protocol (8 samples, T=1.0,
# top-p 0.7, 4096 tokens) on one GPU, by default the RTX 4090 48GB, so it can run while the
# 5090s train.
#
#   bash scripts/eval.sh base
#   bash scripts/eval.sh $CKPT_ROOT/<exp>/checkpoints/global_step_42          # label: global_step_42
#   bash scripts/eval.sh $CKPT_ROOT/<exp>/checkpoints/global_step_42 final    # custom label
#
# Required env: MODEL_DIR, DATA_DIR. Optional: RESULTS_DIR, CUDA_VISIBLE_DEVICES (default 2),
# GRADER (default math_verify; both graders are always recorded).
set -euo pipefail

BUILD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL_DIR:?set MODEL_DIR}"
: "${DATA_DIR:?set DATA_DIR}"
RESULTS_DIR=${RESULTS_DIR:-$BUILD_DIR/results}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}

TARGET=${1:?usage: eval.sh base|<global_step_dir> [label]}
if [[ "$TARGET" == base ]]; then
  MODEL="$MODEL_DIR"; LABEL=${2:-base}
else
  MODEL="$TARGET/actor/huggingface"; LABEL=${2:-$(basename "$TARGET")}
fi

python3 "$BUILD_DIR/eval/eval_math.py" \
  --model "$MODEL" --tokenizer "$MODEL_DIR" --data-dir "$DATA_DIR" \
  --label "$LABEL" --grader "${GRADER:-math_verify}" \
  --out "$RESULTS_DIR/$LABEL.json" --save-samples
