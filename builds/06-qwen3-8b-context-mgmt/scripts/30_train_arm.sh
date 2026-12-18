#!/usr/bin/env bash
# Train one arm: Qwen3-8B + LoRA on the 2x RTX 5090 box through FoldAgent's trainer.
# Usage: SEED=0 scripts/30_train_arm.sh <arm> [extra Hydra overrides, they win]
# Needs: the retriever and the router (no policy upstream) running.
source "$(dirname "$0")/common.sh"
ARM="${1:?arm}"; shift || true
SEED="${SEED:-0}"
require_patch_if_needed "$ARM"
EXP="${ARM}_s${SEED}"
OUT="$RUNS_DIR/train/$EXP"; mkdir -p "$OUT"
mapfile -t OVR < <(python -m ctxmgmt.arms train "$ARM" --exp "$EXP" \
  --train-file "${TRAIN_FILE:-$DATA_DIR/bc_train_filtered.parquet}" --val-file "$DATA_DIR/bc_test.parquet")
python -m ctxmgmt.arms check "$ARM" > "$OUT/memory_budget.md"
printf '%s\n' "${OVR[@]}" "$@" > "$OUT/overrides.txt"
git -C "$FOLDAGENT_DIR" rev-parse HEAD > "$OUT/foldagent_commit.txt"
cd "$FOLDAGENT_DIR" || die "no FoldAgent at $FOLDAGENT_DIR"
CUDA_VISIBLE_DEVICES="${GPUS:-0,1}" python -m scripts.train_fold "${OVR[@]}" \
  trainer.default_local_dir="$OUT/ckpt" ++data.seed="$SEED" "$@" 2>&1 | tee "$OUT/train.log"
