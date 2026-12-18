#!/usr/bin/env bash
# Clone FoldAgent (Apache-2.0) and record the exact commit, so every run is reproducible.
source "$(dirname "$0")/common.sh"
if [[ ! -d "$FOLDAGENT_DIR/.git" ]]; then
  git clone "$FOLDAGENT_REPO" "$FOLDAGENT_DIR"
fi
if [[ -n "$FOLDAGENT_COMMIT" ]]; then
  git -C "$FOLDAGENT_DIR" checkout "$FOLDAGENT_COMMIT"
fi
git -C "$FOLDAGENT_DIR" submodule update --init --recursive
git -C "$FOLDAGENT_DIR" rev-parse HEAD | tee "$RUNS_DIR/foldagent_commit.txt"
echo "Pin it: export FOLDAGENT_COMMIT=$(cat "$RUNS_DIR/foldagent_commit.txt") (put it in your shell rc)."
echo "Install into the pinned Docker image / venv from Week 1:"
echo "  pip install -r $FOLDAGENT_DIR/requirements.txt   # check it does not replace your torch/vllm pins"
