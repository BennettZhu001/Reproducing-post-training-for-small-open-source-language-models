#!/usr/bin/env bash
# Paper 1 pilot on the 4090 through the GiGPO thread's verl-agent scripts.
# Usage: scripts/50_continual_pilot.sh [dry]
# Runs every condition x seed in the config, in an order that gives a usable result
# early: seed 0 of each condition first, then seeds 1 and 2.
source "$(dirname "$0")/common.sh"
CFG="$THREAD_DIR/configs/continual/pilot_1p5b.yaml"
: "${VERL_AGENT_DIR:?set VERL_AGENT_DIR to the verl-agent checkout the GiGPO thread pinned (20bd331)}"
DRY=(); [[ "${1:-}" == dry ]] && DRY=(--dry-run)
python -m continual.run_pilot plan --config "$CFG"
for seed in 0 1 2; do
  for cond in seq joint replay; do
    python -m continual.run_pilot run --config "$CFG" --condition "$cond" --seed "$seed" "${DRY[@]}"
  done
done
python -m continual.run_pilot report --config "$CFG" | tee "$RUNS_DIR/continual_report.md"
