#!/usr/bin/env bash
# vLLM OpenAI server for evaluation: the base model plus any trained LoRA adapters,
# each served under its arm's name, so one server evaluates every arm.
# Usage: GPUS=0,1 TP=2 scripts/12_serve_policy.sh [e2_summary=runs/e2_summary/lora ...]
# On the 4090 alone: GPUS=<its index> TP=1 UTIL=0.90.
#
# Qwen3.5-9B comparison column (zero-shot only, decided 2026-12-18):
#   POLICY_MODEL=Qwen/Qwen3.5-9B SERVED_NAME=qwen3.5-9b GPUS=<4090> TP=1 UTIL=0.90 scripts/12_serve_policy.sh
# Run it from the project's pinned stack (vLLM 0.34), not FoldAgent's env: Qwen3.5 needs a recent
# vLLM, and eval_bc.py only talks HTTP to it. The vision tower is loaded but given no image slots.
source "$(dirname "$0")/common.sh"
SERVED_NAME="${SERVED_NAME:-qwen3-8b}"
EXTRA=()
if [[ $# -gt 0 ]]; then
  EXTRA+=(--enable-lora --max-lora-rank 64 --max-loras "$#" --lora-modules "$@")
fi
if [[ "$POLICY_MODEL" == *Qwen3.5* ]]; then
  EXTRA+=(--limit-mm-per-prompt '{"image": 0, "video": 0}')
fi
CUDA_VISIBLE_DEVICES="${GPUS:-0,1}" exec vllm serve "$POLICY_MODEL" \
  --served-model-name "$SERVED_NAME" --port "$POLICY_PORT" \
  --tensor-parallel-size "${TP:-2}" --gpu-memory-utilization "${UTIL:-0.85}" \
  --max-model-len 16384 --enable-prefix-caching --enable-chunked-prefill \
  --generation-config auto "${EXTRA[@]}"
