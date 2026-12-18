#!/usr/bin/env bash
# Run a queue of runs one after another on one GPU slot, exporting each run's checkpoints after it
# finishes (the next stage of a staged run needs export/final/lora_adapter).
#
#   bash scripts/run_queue.sh 0   A0 SA2_code H4 ...      # 5090 #0
#   bash scripts/run_queue.sh 1   I0 SB2_code C0 ...      # 5090 #1
#   bash scripts/run_queue.sh 0,1 R0                      # both 5090s (full fine-tuning)
#
# analysis/budget.py prints a balanced pair of queues from the grid and your step times.
# - A run that continues another run (staged stages) waits until that run's export appears, so the
#   two queues can be started at the same time.
# - A run whose export/final exists is skipped, so re-running the same queue after a crash resumes it
#   (verl itself resumes a half-finished run from its last checkpoint: trainer.resume_mode=auto).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GPUS="$1"; shift
T4_RUNS="$(python -c 'import os,sys; print(os.path.abspath(os.path.expanduser(os.environ.get("T4_RUNS","~/t4/runs"))))')"
for RUN in "$@"; do
  if [ -e "$T4_RUNS/$RUN/export/final" ]; then
    echo "[queue $GPUS] $RUN already done, skipping"; continue
  fi
  ok=1
  while read -r NEED; do
    [ -e "$NEED" ] && continue
    case "$NEED" in
      "$T4_RUNS"/*)
        echo "[queue $GPUS] $RUN waits for $NEED"
        while [ ! -e "$NEED" ]; do sleep 60; done ;;
      *)
        echo "[queue $GPUS] $RUN needs $NEED, which no run produces (data or model prep missing?)"; ok=0 ;;
    esac
  done < <(python "$HERE/scripts/launch.py" needs "$RUN")
  if [ "$ok" = 0 ]; then echo "[queue $GPUS] skipping $RUN"; continue; fi
  echo "[queue $GPUS] $(date '+%F %T') start $RUN"
  if python "$HERE/scripts/launch.py" run "$RUN" --gpus "$GPUS"; then
    python "$HERE/scripts/export_ckpt.py" "$RUN" --steps all \
      || echo "[queue $GPUS] export of $RUN failed; stages that continue from it will wait"
    echo "[queue $GPUS] $(date '+%F %T') done $RUN"
  else
    echo "[queue $GPUS] $(date '+%F %T') FAILED $RUN (see $T4_RUNS/$RUN/train.log); continuing"
  fi
done
