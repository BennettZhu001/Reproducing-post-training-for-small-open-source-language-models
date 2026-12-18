#!/usr/bin/env bash
# Two parts:
#  (a) ON THE MAC:  mlx_lm.server with the judge model (one model serves every judge alias).
#  (b) ON THE GPU BOX: the router (ctxmgmt/judge_proxy.py) that FoldAgent talks to.
# Usage: scripts/11_serve_judge.sh mac      # on the Mac
#        scripts/11_serve_judge.sh router   # on the GPU box (add POLICY=1 in eval mode)
#
# Judge choice: Qwen3-30B-A3B-Instruct-2507 (3B active, no thinking) keeps up with
# E4's scope calls (several per trajectory). BrowseComp-Plus's official judge is
# Qwen3-32B: run the final evals with JUDGE_MODEL=mlx-community/Qwen3-32B-8bit and
# compare 100 judgments (docs/context_management.md, "Judge audit").
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  mac)
    exec mlx_lm.server --model "$JUDGE_MODEL" --host 0.0.0.0 --port 8080 ;;
  router)
    POLICY_ARGS=()
    [[ "${POLICY:-0}" == 1 ]] && POLICY_ARGS=(--policy-upstream "http://127.0.0.1:$POLICY_PORT/v1")
    exec python -m ctxmgmt.judge_proxy --judge-upstream "$JUDGE_UPSTREAM" --judge-model "$JUDGE_MODEL" \
      --port "$ROUTER_PORT" --log "$RUNS_DIR/judge_log.jsonl" "${POLICY_ARGS[@]}" ;;
  *) die "usage: $0 mac|router" ;;
esac
