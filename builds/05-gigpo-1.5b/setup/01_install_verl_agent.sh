#!/usr/bin/env bash
# Main conda env `verl-agent` (Python 3.12): verl-agent @ pinned commit + vLLM 0.11.0 (torch 2.8.0+cu128)
# + flash-attn 2.8.3 + ALFWorld + the search client. One env serves both the 5090s and the 4090.
#   bash setup/01_install_verl_agent.sh            (~20 min plus ~2 GB of ALFWorld data)
#
# Differences from the verl-agent README, and why:
#   torch from the cu128 index: the PyPI default build may lack sm_120 kernels; the 5090s need CUDA 12.8.
#   flash-attn 2.8.3 wheel instead of building 2.7.4.post1: the 2.8.3 release wheels include sm_120.
source "$(dirname "$0")/lib_install.sh"

activate_env "${CONDA_ENV:-verl-agent}" 3.12
install_torch_vllm
install_flash_attn
clone_verl_agent
pip install -e "$VERL_AGENT_DIR"

# ALFWorld (README section 1)
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
alfworld-download -f

# Search client (README section 3). The retriever server has its own env: setup/03_install_retriever.sh.
pip install -e "$VERL_AGENT_DIR/agent_system/environments/env_package/search/third_party"
pip install gym==0.26.2

pip install pytest
python "$BUILD_DIR/setup/check_stack.py" --envs alfworld
log "done. Next: bash setup/02_install_webshop.sh, then the smoke test in README.md"
