#!/usr/bin/env bash
# Install the two pinned toolchains this build uses, each in its own uv-managed venv:
#
#   third_party/open-instruct  @ 65fc1b99  training (grpo_fast.py: Ray + vLLM 0.12 + DeepSpeed,
#                                          torch 2.9 / CUDA 12.9 wheels -> supports sm_120 5090s)
#   third_party/olmes          @ 5a51f502  evaluation (OLMES: vLLM 0.11, torch 2.8 / CUDA 12.8)
#
# The two need different torch/vLLM versions, which is why they do not share a venv.
#
# Usage (from builds/02-olmo2-1b-rlvr/):
#   bash setup/install.sh                  # both toolchains
#   bash setup/install.sh --allow-offload  # also patch open-instruct for the 2x5090_offload profile
#   bash setup/install.sh --train-only | --eval-only
#
# Needs: git, uv (https://docs.astral.sh/uv/), an NVIDIA driver new enough for CUDA 12.9
# (R575+ for the 5090s), ~40 GB free disk for the two venvs + HF cache.
set -euo pipefail

OPEN_INSTRUCT_SHA=65fc1b9998337bd158c88d75ab3354885f0d78c4   # Ai2's "modern reproduction" commit (PR #1318)
OLMES_SHA=5a51f502d463b8cdc4a2dcad7d7096c41ff1197e           # OLMES main, 2026-03-24

BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD="${BUILD_DIR}/third_party"
mkdir -p "${THIRD}"

ALLOW_OFFLOAD=0; DO_TRAIN=1; DO_EVAL=1
for arg in "$@"; do
  case "$arg" in
    --allow-offload) ALLOW_OFFLOAD=1 ;;
    --train-only) DO_EVAL=0 ;;
    --eval-only) DO_TRAIN=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 1 ;;
  esac
done

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }

# Fetch exactly one commit. 65fc1b99 lives on a PR branch, so a normal clone of main
# would not contain it; GitHub serves any reachable commit when asked by full SHA.
fetch_pinned() {
  local url="$1" dir="$2" sha="$3"
  if [ ! -d "${dir}/.git" ]; then
    git init -q "${dir}"
    git -C "${dir}" remote add origin "${url}"
  fi
  if [ "$(git -C "${dir}" rev-parse HEAD 2>/dev/null || true)" != "${sha}" ]; then
    git -C "${dir}" fetch -q --depth 1 origin "${sha}"
    git -C "${dir}" checkout -q --force FETCH_HEAD
  fi
  echo "[install] $(basename "${dir}") at $(git -C "${dir}" rev-parse --short HEAD)"
}

if [ "${DO_TRAIN}" = 1 ]; then
  fetch_pinned https://github.com/allenai/open-instruct.git "${THIRD}/open-instruct" "${OPEN_INSTRUCT_SHA}"
  ( cd "${THIRD}/open-instruct" && uv sync )
  if [ "${ALLOW_OFFLOAD}" = 1 ]; then
    # DeepSpeed refuses ZeRO-Offload with a client torch.optim.AdamW unless told otherwise.
    # One added key in get_train_ds_config(); idempotent.
    utils="${THIRD}/open-instruct/open_instruct/utils.py"
    if ! grep -q zero_force_ds_cpu_optimizer "${utils}"; then
      python3 - "${utils}" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
anchor = '        "gradient_clipping": max_norm,\n'
assert src.count(anchor) == 1, "anchor not found exactly once; open-instruct changed?"
src = src.replace(anchor, anchor + '        "zero_force_ds_cpu_optimizer": False,  # patched by setup/install.sh --allow-offload\n')
open(path, "w").write(src)
PY
      echo "[install] patched open-instruct for optimizer offload"
    fi
  fi
fi

if [ "${DO_EVAL}" = 1 ]; then
  fetch_pinned https://github.com/allenai/olmes.git "${THIRD}/olmes" "${OLMES_SHA}"
  ( cd "${THIRD}/olmes" && uv sync --group gpu )   # gpu group = vLLM backend
fi

cat <<EOF

[install] done. Next:
  1. nvidia-smi -L   # note which index is which card; edit configs/hardware/*.yaml if needed
  2. (cd third_party/open-instruct && uv run python ${BUILD_DIR}/setup/env_check.py --tokenizer)
  3. (cd third_party/open-instruct && uv run python ${BUILD_DIR}/setup/env_check.py --vllm --gpu <idx>)
  4. huggingface-cli login is NOT required: every model and dataset used here is public.
EOF
