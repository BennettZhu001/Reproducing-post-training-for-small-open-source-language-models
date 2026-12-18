#!/usr/bin/env bash
# Evaluate one checkpoint with OLMES, using Ai2's Tulu-3 task configs (the ones behind the
# OLMo-2-1B model-card numbers).
#
#   scripts/eval_ckpt.sh --model allenai/OLMo-2-0425-1B-DPO --out eval_out/official/DPO/main/full
#   scripts/eval_ckpt.sh --model allenai/OLMo-2-0425-1B-RLVR1 --revision step_400 --suite quick --out ...
#   scripts/eval_ckpt.sh --model runs/e3_stage1/final --step 400 --label e3_stage1 --out ...
#
# Suites:
#   full        gsm8k::tulu (8-shot CoT, 1,319 q) | minerva_math::tulu (4-shot, 5,000 q, 7 subjects)
#               | ifeval::tulu (541 prompts, prompt-level loose)          ~20-30 min on one card
#   quick       same but MATH-500 instead of full MATH                     ~8-12 min
#   regression  mmlu:mc, bbh:cot-v1, drop, popqa, truthfulqa (Tulu configs): did RL hurt
#               anything it was not trained on?  (AlpacaEval and Safety need extra setup)
#
# Controlled variables (do not change between models you want to compare):
#   TOKENIZER   every model is scored with the official 1B-Instruct tokenizer + chat template,
#               because checkpoints saved by open-instruct carry "{{ bos_token }}" in their
#               template while Ai2's 1B releases do not (see env_check.py --tokenizer).
#   ADD_BOS     0 = no BOS, as in the released template. Set 1 only to measure the BOS effect.
#   decoding    greedy, max_gen_toks from the task config (OLMES defaults).
set -euo pipefail

BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLMES_DIR="${OLMES_DIR:-${BUILD_DIR}/third_party/olmes}"
TOKENIZER="${TOKENIZER:-allenai/OLMo-2-0425-1B-Instruct}"
ADD_BOS="${ADD_BOS:-0}"
GPU_UTIL="${GPU_UTIL:-0.85}"

MODEL=""; REVISION=""; OUT=""; SUITE="full"; LABEL=""; STEP=""; GPU="${EVAL_GPU:-0}"
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --step) STEP="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
[ -n "${MODEL}" ] && [ -n "${OUT}" ] || { echo "usage: $0 --model M --out DIR [--revision R] [--suite S]" >&2; exit 1; }

case "${SUITE}" in
  full)       TASKS=(gsm8k::tulu minerva_math::tulu ifeval::tulu) ;;
  quick)      TASKS=(gsm8k::tulu minerva_math_500::tulu ifeval::tulu) ;;
  regression) TASKS=(mmlu:mc::tulu bbh:cot-v1::tulu drop::llama3 popqa::tulu truthfulqa::tulu) ;;
  *) echo "unknown suite ${SUITE}" >&2; exit 1 ;;
esac

# Local paths must be absolute because OLMES runs from its own directory.
if [ -e "${MODEL}" ]; then MODEL="$(cd "${MODEL}" && pwd)"; fi
mkdir -p "${OUT}"; OUT="$(cd "${OUT}" && pwd)"

if [ -s "${OUT}/metrics-all.jsonl" ] && [ -s "${OUT}/meta.json" ]; then
  echo "[eval] already done: ${OUT}"; exit 0
fi

BOS_JSON=$([ "${ADD_BOS}" = 1 ] && echo true || echo false)
MODEL_ARGS=$(printf '{"tokenizer": "%s", "add_bos_token": %s, "max_length": 4096, "gpu_memory_utilization": %s}' \
  "${TOKENIZER}" "${BOS_JSON}" "${GPU_UTIL}")
REV_ARGS=(); [ -n "${REVISION}" ] && REV_ARGS=(--revision "${REVISION}")

echo "[eval] ${MODEL}${REVISION:+@${REVISION}}  suite=${SUITE}  gpu=${GPU}  -> ${OUT}"
START=$(date +%s)
# OLMES sets tensor_parallel_size = number of visible GPUs, so expose exactly one.
( cd "${OLMES_DIR}" && CUDA_VISIBLE_DEVICES="${GPU}" uv run olmes \
    --model "${MODEL}" "${REV_ARGS[@]}" \
    --model-type vllm \
    --model-args "${MODEL_ARGS}" \
    --task "${TASKS[@]}" \
    --output-dir "${OUT}" ) 2>&1 | tee "${OUT}/olmes.log"

python3 - "$OUT" <<PY
import json, sys, time
json.dump({
    "label": "${LABEL}" or "${MODEL}".rstrip("/").split("/")[-1],
    "model": "${MODEL}", "revision": "${REVISION}" or None,
    "step": int("${STEP}") if "${STEP}" else None,
    "suite": "${SUITE}", "tasks": "${TASKS[*]}".split(),
    "tokenizer": "${TOKENIZER}", "add_bos": ${ADD_BOS} == 1,
    "olmes_commit": "$(git -C "${OLMES_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)",
    "seconds": $(( $(date +%s) - START )),
    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}, open(sys.argv[1] + "/meta.json", "w"), indent=2)
PY
echo "[eval] done in $(( $(date +%s) - START )) s"
