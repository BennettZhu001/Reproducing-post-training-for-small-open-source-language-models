#!/usr/bin/env bash
# Paired comparison of every evaluated arm against E0 on the same 150 test questions.
# Usage: PHASE=zero_shot|trained scripts/40_compare_arms.sh
#        PHASE=zero_shot ZS_MODEL=qwen3.5-9b scripts/40_compare_arms.sh   # the Qwen3.5-9B column
source "$(dirname "$0")/common.sh"
ARGS=()
for d in "$RUNS_DIR"/eval/*/; do
  arm="$(basename "$d")"
  if [[ "${PHASE:-trained}" == zero_shot ]]; then pat="$d/${ZS_MODEL:-qwen3-8b}/bc_test/*/results_*.json"
  else pat="$d/$arm/bc_test/*/results_*.json"; fi
  compgen -G "$pat" >/dev/null && ARGS+=(--arm "$arm=$pat")
done
python -m ctxmgmt.analysis "${ARGS[@]}" --baseline "${BASELINE:-e0_react}" | tee "$RUNS_DIR/compare_${PHASE:-trained}${ZS_MODEL:+_$ZS_MODEL}.md"
