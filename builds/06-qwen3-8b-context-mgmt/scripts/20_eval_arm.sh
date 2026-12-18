#!/usr/bin/env bash
# Evaluate one arm with FoldAgent's eval_bc.py at the 16k budget.
# Usage: scripts/20_eval_arm.sh <arm> [served_model_name] [split] [tag]
#   served_model_name: qwen3-8b (zero-shot) or the arm's LoRA name on 12_serve_policy.sh
#   split: bc_test (default) or bc_train (pass-rate runs)
# Needs: 12_serve_policy.sh, 11_serve_judge.sh router with POLICY=1, the retriever.
source "$(dirname "$0")/common.sh"
ARM="${1:?arm}"; MODEL="${2:-qwen3-8b}"; SPLIT="${3:-bc_test}"; TAG="${4:-$(date +%Y%m%d_%H%M%S)}"
require_patch_if_needed "$ARM"
mapfile -t FLAGS < <(python -m ctxmgmt.arms eval "$ARM")
OUT="$RUNS_DIR/eval/$ARM/$MODEL/$SPLIT/$TAG"; mkdir -p "$OUT"
cd "$FOLDAGENT_DIR" || die "no FoldAgent at $FOLDAGENT_DIR"
python -m scripts.eval_bc --data_path "$DATA_DIR/$SPLIT.parquet" --output_dir "$OUT" \
  --model_name "$MODEL" --num_workers "${WORKERS:-32}" --local_search_url "$LOCAL_SEARCH_URL" \
  "${FLAGS[@]}" 2>&1 | tee "$OUT/eval.log"
