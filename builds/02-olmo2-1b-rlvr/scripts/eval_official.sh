#!/usr/bin/env bash
# Evaluate Ai2's released OLMo-2-0425-1B checkpoints with our harness. No training needed,
# so this can run on the 4090 while the 5090s do smoke tests.
#
#   scripts/eval_official.sh calib     # E0: SFT, DPO, RLVR1, Instruct @ main, full suite (~2 h)
#   scripts/eval_official.sh curve1    # E1a: RLVR1 step_0..step_2600 quick, + full at 200/400 (~3 h)
#   scripts/eval_official.sh curve2    # E1b: Instruct step_0..step_2600 quick, + full at 200/400 (~3 h)
#   scripts/eval_official.sh all
#
# E0 calibrates the harness: if our numbers on Ai2's own models do not match the model
# card, a gap on our trained models means nothing yet. E1 gives the reference learning
# curve, so our run is compared with Ai2's run at the same step, not only at the end.
set -euo pipefail
BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${EVAL_ROOT:-${BUILD_DIR}/eval_out}/official"
EVAL="${BUILD_DIR}/scripts/eval_ckpt.sh"

calib() {
  for name in SFT DPO RLVR1 Instruct; do
    "${EVAL}" --model "allenai/OLMo-2-0425-1B-${name}" --label "official-${name}" \
      --suite full --out "${OUT_ROOT}/${name}/main/full"
  done
}

curve() {  # $1 = RLVR1 | Instruct
  local name="$1"
  for step in $(seq 200 200 2600); do
    "${EVAL}" --model "allenai/OLMo-2-0425-1B-${name}" --revision "step_${step}" --step "${step}" \
      --label "official-${name}" --suite quick --out "${OUT_ROOT}/${name}/step_${step}/quick"
  done
  # full suite (all 5,000 MATH problems, SE ~0.6 pts vs ~1.7 on MATH-500) at the steps our
  # 400-step runs are judged on
  for step in 200 400; do
    "${EVAL}" --model "allenai/OLMo-2-0425-1B-${name}" --revision "step_${step}" --step "${step}" \
      --label "official-${name}" --suite full --out "${OUT_ROOT}/${name}/step_${step}/full"
  done
  # step 0 of each stage = its init checkpoint, on the same quick suite
  local init=$([ "${name}" = RLVR1 ] && echo DPO || echo RLVR1)
  "${EVAL}" --model "allenai/OLMo-2-0425-1B-${init}" --step 0 --label "official-${name}" \
    --suite quick --out "${OUT_ROOT}/${name}/step_0/quick"
}

case "${1:-}" in
  calib) calib ;;
  curve1) curve RLVR1 ;;
  curve2) curve Instruct ;;
  all) calib; curve RLVR1; curve Instruct ;;
  *) echo "usage: $0 calib|curve1|curve2|all" >&2; exit 1 ;;
esac
