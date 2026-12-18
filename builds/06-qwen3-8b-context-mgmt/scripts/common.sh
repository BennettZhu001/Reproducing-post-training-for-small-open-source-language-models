#!/usr/bin/env bash
# Shared paths and endpoints. Every script sources this; override any value in your shell.
set -euo pipefail

THREAD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export THREAD_DIR
export PYTHONPATH="$THREAD_DIR${PYTHONPATH:+:$PYTHONPATH}"

# FoldAgent (verl agent-loop re-implementation of Context-Folding). Pin the commit
# after the first clone: scripts/01_setup_foldagent.sh writes it to runs/foldagent_commit.txt.
export FOLDAGENT_DIR="${FOLDAGENT_DIR:-$HOME/src/FoldAgent}"
export FOLDAGENT_REPO="${FOLDAGENT_REPO:-https://github.com/sunnweiwei/FoldAgent.git}"
export FOLDAGENT_COMMIT="${FOLDAGENT_COMMIT:-}"

export DATA_DIR="${DATA_DIR:-$THREAD_DIR/data}"
export RUNS_DIR="${RUNS_DIR:-$THREAD_DIR/runs}"
mkdir -p "$DATA_DIR" "$RUNS_DIR"

# Services. The retriever and the judge run on the Mac Studio; the router runs on the GPU box.
export MAC_HOST="${MAC_HOST:-mac-studio.local}"
export LOCAL_SEARCH_URL="${LOCAL_SEARCH_URL:-http://$MAC_HOST:8000}"
export JUDGE_UPSTREAM="${JUDGE_UPSTREAM:-http://$MAC_HOST:8080/v1}"
export JUDGE_MODEL="${JUDGE_MODEL:-mlx-community/Qwen3-30B-A3B-Instruct-2507-8bit}"
export ROUTER_PORT="${ROUTER_PORT:-8100}"
export POLICY_PORT="${POLICY_PORT:-8001}"
# FoldAgent's graders: the OpenAI SDK reads OPENAI_BASE_URL; the scope judge posts to OPENAI_URL.
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:$ROUTER_PORT/v1}"
export OPENAI_URL="${OPENAI_URL:-$OPENAI_BASE_URL/chat/completions}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"

export POLICY_MODEL="${POLICY_MODEL:-Qwen/Qwen3-8B}"

die() { echo "error: $*" >&2; exit 1; }

# E1 needs a hook in FoldAgent; refuse to run it silently as E2.
require_patch_if_needed() {
  local arm="$1"
  if grep -q "requires_patch: true" "$THREAD_DIR/configs/arms/$arm.yaml"; then
    grep -rq "obs_mask" "$FOLDAGENT_DIR/agents/" \
      || die "$arm needs the E1 hook in $FOLDAGENT_DIR/agents/fold_agent.py (docs/context_management.md, 'Wiring E1 into FoldAgent'). Without it FoldAgent would run the summary arm instead."
  fi
}
