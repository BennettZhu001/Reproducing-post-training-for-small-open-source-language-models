#!/usr/bin/env bash
# One-time Python environment for this build, pinned to what verl 0.10.0 tests against:
# Python 3.12, torch 2.14 (CUDA 13.0 wheels), vLLM 0.34.0, transformers 5.18.0,
# flash-attn 2.8.3 (prebuilt in verl's wheelhouse, no source build).
#
# CUDA 13.0 wheels need an NVIDIA driver >= 580 (see the top right of `nvidia-smi`).
# RTX 5090 is compute capability 12.0 (sm_120) and RTX 4090 is 8.9; both are covered.
#
#   bash scripts/setup_env.sh            # creates $VENV (default ~/venvs/verl-0.10)
#   source ~/venvs/verl-0.10/bin/activate
set -euo pipefail

VENV=${VENV:-$HOME/venvs/verl-0.10}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
uv venv --python 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install "vllm==0.34.0" "transformers==5.18.0"
uv pip install "flash-attn==2.8.3" \
  --index-url https://verl-project.github.io/verl-wheelhouse/cu130/torch2.14/simple/ \
  || echo "WARNING: flash-attn wheel not installed; see README 'Troubleshooting' for the sdpa fallback"
uv pip install "verl==0.10.0" "math-verify==0.9.0" tensorboard pytest

python "$HERE/check_env.py"
