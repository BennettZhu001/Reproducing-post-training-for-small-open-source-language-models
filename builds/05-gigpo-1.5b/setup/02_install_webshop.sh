#!/usr/bin/env bash
# WebShop conda env `verl-agent-webshop` (Python 3.10, required by WebShop's dependencies).
#   bash setup/02_install_webshop.sh       (~1-2 h: ~10 GB of product data and four Lucene indexes)
#
# Upstream pins torch 2.6.0+cu124 and vllm 0.8.2 for WebShop, which cannot run on an RTX 5090 (sm_120).
# This script uses the same torch 2.8 / vLLM 0.11 / flash-attn 2.8.3 stack as the main env, so WebShop
# runs on either GPU type. It installs WebShop's requirements minus four pins: torch and transformers
# (replaced by the newer stack), gradio (only used by the human web demo) and pydantic (vLLM needs a
# newer one). This combination is not upstream-tested; the smoke test is the check.
source "$(dirname "$0")/lib_install.sh"

activate_env "${CONDA_ENV:-verl-agent-webshop}" 3.10
conda install -y -c conda-forge openjdk=11 faiss-cpu mkl   # pyserini needs Java 11
clone_verl_agent
WS="$VERL_AGENT_DIR/agent_system/environments/env_package/webshop/webshop"

grep -vE '^(torch|transformers|gradio|pydantic)==' "$WS/requirements.txt" > /tmp/webshop_requirements.txt
pip install -r /tmp/webshop_requirements.txt
install_torch_vllm
install_flash_attn
pip install -e "$VERL_AGENT_DIR"
python -m spacy download en_core_web_lg
python -m spacy download en_core_web_sm

# Product data (equivalent of `setup.sh -d all`). The default config trains on the 1k-product file but
# searches the full product index, so the full data and index are needed. If gdown hits a Google Drive
# quota, paste a Drive cookie into ~/.cache/gdown/cookies.txt (see the verl-agent README) and re-run.
mkdir -p "$WS/data" && cd "$WS/data"
for id in 1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib 1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu \
          1A2whVgOO0euk5O13n2iYDM0bQRkkRduB 1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi 14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O; do
  gdown --continue "https://drive.google.com/uc?id=$id"
done
cd "$WS/search_engine"
mkdir -p resources resources_100 resources_1k resources_100k indexes
python convert_product_file_format.py
bash run_indexing.sh

pip install pytest
python "$BUILD_DIR/setup/check_stack.py" --envs webshop
log "done. Smoke test: conda activate verl-agent-webshop && bash scripts/run.sh webshop gigpo smoke"
