#!/usr/bin/env bash
# Day 1 gate: sampled zero-shot runs on the 680 training questions, then keep the questions
# Qwen3-8B sometimes (but not always) solves.
#
# Pass rates are pooled over E0, E2 and E3 (K runs each). Filtering with E0 alone would keep
# only questions answerable inside 16k without context management, which biases the training
# set against the very arms we are testing.
#
# Sampling must be on: 12_serve_policy.sh passes --generation-config auto, so vLLM uses Qwen3's
# defaults (T=0.6, top_p=0.95) unless the client sends temperature=0 (check one request in the
# vLLM log). With two policy servers (5090 pair on :8001, 4090 on :8002), start one router
# per server and split the arms, then filter once both finish:
#   ROUTER_PORT=8100 SKIP_FILTER=1 ARMS="e0_react e2_summary" scripts/21_passrate_gate.sh &
#   ROUTER_PORT=8101 SKIP_FILTER=1 ARMS="e3_fold" scripts/21_passrate_gate.sh; wait
#   ARMS="" scripts/21_passrate_gate.sh      # filter only
source "$(dirname "$0")/common.sh"
ARMS="${ARMS:-e0_react e2_summary e3_fold}"; K="${K:-2}"
for arm in $ARMS; do
  for k in $(seq 1 "$K"); do
    "$THREAD_DIR/scripts/20_eval_arm.sh" "$arm" qwen3-8b bc_train "passrate_run$k"
  done
done
[[ "${SKIP_FILTER:-0}" == 1 ]] && exit 0
python -m ctxmgmt.passrate --results "$RUNS_DIR/eval/*/qwen3-8b/bc_train/passrate_run*/results_*.json" \
  --train "$DATA_DIR/bc_train.parquet" --out "$DATA_DIR/bc_train_filtered.parquet" \
  --lo "${LO:-0.05}" --hi "${HI:-0.95}" --min-kept "${MIN_KEPT:-150}" | tee "$RUNS_DIR/passrate_gate.json"
