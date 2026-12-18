#!/usr/bin/env bash
# vLLM OpenAI server for evaluation: the base model plus any trained LoRA adapters,
# each served under its arm's name, so one server evaluates every arm.
# Usage: GPUS=0,1 TP=2 scripts/12_serve_policy.sh [e2_summary=runs/e2_summary/lora ...]
# On the 4090 alone: GPUS=2 TP=1 UTIL=0.90.
source "$(dirname "$0")/common.sh"
LORA_ARGS=()
if [[ $# -gt 0 ]]; then
  LORA_ARGS=(--enable-lora --max-lora-rank 64 --max-loras "$#" --lora-modules "$@")
fi
CUDA_VISIBLE_DEVICES="${GPUS:-0,1}" exec vllm serve "$POLICY_MODEL" \
  --served-model-name qwen3-8b --port "$POLICY_PORT" \
  --tensor-parallel-size "${TP:-2}" --gpu-memory-utilization "${UTIL:-0.85}" \
  --max-model-len 16384 --enable-prefix-caching --enable-chunked-prefill \
  --generation-config auto "${LORA_ARGS[@]}"
