#!/usr/bin/env bash
# Evaluate a saved checkpoint, several times with different env seeds, then summarize.
#
#   scripts/eval.sh <env> <ckpt_dir>/global_step_N <profile> [n_repeats=4] [extra Hydra overrides...]
#
# Each repeat is one verl-agent validation pass (trainer.val_only=True): 128 ALFWorld episodes drawn from
# valid_seen, or 256 WebShop test goals, or the whole val parquet for search. Repeats use env seeds
# 1000, 2000, ... so they sample different episodes. One pass has a binomial SE of about 3 pp at 85% success;
# 4 passes bring it to about 1.5 pp. Writes logs to $RUNS_ROOT/eval_<name>_r<i>/ and prints the summary;
# COMPARE=<paper row> (e.g. GiGPO_w_std, GiGPO_wo_std, GRPO) adds the comparison with eval/paper_targets.json.
#
# ALGO only matters for the advantage estimator, which validation never uses, so it is fixed to gigpo.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ $# -ge 3 ]] || { sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 1; }
ENV_NAME="$1"; CKPT="$(realpath -m "$2")"; PROFILE_NAME="$3"; N_REP="${4:-4}"; shift 3; [[ $# -gt 0 ]] && shift
[[ "$N_REP" =~ ^[0-9]+$ ]] || die "n_repeats must be an integer (pass it before any Hydra overrides), got '$N_REP'"
[[ "$(basename "$CKPT")" == global_step_* ]] || die "checkpoint path must end in global_step_N, got $CKPT"
[[ -d "$CKPT/actor" || "${DRY_RUN:-0}" == 1 ]] || die "no actor/ folder in $CKPT"

RUN_NAME="$(basename "$(dirname "$(dirname "$CKPT")")")_$(basename "$CKPT")"
LOGS=()
for ((r = 0; r < N_REP; r++)); do
  EXP_NAME="eval_${RUN_NAME}_r$r" SEED=$(( 1000 * (r + 1) )) LOGGER="['console']" \
    "$BUILD_DIR/scripts/run.sh" "$ENV_NAME" gigpo "$PROFILE_NAME" \
      trainer.val_only=True trainer.val_before_train=True \
      trainer.resume_mode=resume_path trainer.resume_from_path="$CKPT" \
      trainer.save_freq=-1 "$@"
  LOGS+=("$RUNS_ROOT/eval_${RUN_NAME}_r$r")
done
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
python3 "$BUILD_DIR/eval/parse_metrics.py" "${LOGS[@]}" --env "$ENV_NAME" --json "$RUNS_ROOT/eval_${RUN_NAME}.json" \
  ${COMPARE:+--compare "$COMPARE"}
