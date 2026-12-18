# Helpers shared by the install scripts. Source it.
# shellcheck shell=bash
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
set -euo pipefail

TORCH_VERSION=2.8.0          # what vllm==0.11.0 is built against
TORCH_INDEX=https://download.pytorch.org/whl/cu128   # CUDA 12.8 build: has sm_120 (5090) and sm_89 (4090) kernels
VLLM_VERSION=0.11.0          # newest version verl-agent's setup.py allows (vllm>=0.8.5,<=0.11.0)
FLASH_ATTN_VERSION=2.8.3     # release wheels are built with CUDA 12.9 for archs 80;90;100;120

activate_env() {  # activate_env NAME PYTHON_VERSION: create the conda env if needed, then activate it
  set +u   # conda's activation scripts read unset variables
  eval "$(conda shell.bash hook)"
  conda env list | awk '{print $1}' | grep -qx "$1" || conda create -y -n "$1" "python=$2"
  conda activate "$1"
  set -u
  log "conda env $1 ($(python --version))"
}

install_torch_vllm() {
  pip install "torch==$TORCH_VERSION" torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_INDEX"
  pip install "vllm==$VLLM_VERSION"
  python -c "import torch; assert torch.version.cuda.startswith('12.8'), torch.version.cuda; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
}

install_flash_attn() {  # prebuilt wheel matching this torch/python/ABI, else a source build for 4090+5090 only
  local abi py url
  abi=$(python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
  py=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
  url="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch2.8cxx11abi${abi}-${py}-${py}-linux_x86_64.whl"
  if pip install "$url"; then return; fi
  log "prebuilt flash-attn wheel failed; building from source for sm_89 + sm_120 (30-90 min, needs CUDA 12.8+ nvcc)"
  FLASH_ATTN_CUDA_ARCHS="89;120" MAX_JOBS="${MAX_JOBS:-8}" pip install "flash-attn==$FLASH_ATTN_VERSION" --no-build-isolation
}

clone_verl_agent() {  # pinned checkout + this build's ablation patch (defaults are bitwise upstream)
  if [[ ! -d "$VERL_AGENT_DIR/.git" ]]; then
    mkdir -p "$(dirname "$VERL_AGENT_DIR")"
    git clone "$VERL_AGENT_REPO" "$VERL_AGENT_DIR"
  fi
  git -C "$VERL_AGENT_DIR" fetch --quiet origin
  git -C "$VERL_AGENT_DIR" checkout --quiet "$VERL_AGENT_COMMIT"
  local patch="$BUILD_DIR/patches/0001-gigpo-ablation-knobs.patch"
  if git -C "$VERL_AGENT_DIR" apply --reverse --check "$patch" 2>/dev/null; then
    log "ablation patch already applied"
  else
    git -C "$VERL_AGENT_DIR" apply "$patch"
    log "applied $(basename "$patch")"
  fi
}
