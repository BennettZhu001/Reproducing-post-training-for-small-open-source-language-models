#!/usr/bin/env bash
# Search QA (optional, Week 3 stretch): retriever env + e5 index + Search-R1 data.
#   bash setup/03_install_retriever.sh      (~80 GB download: e5 flat index 61 GB + corpus 14 GB)
#
# The retriever env follows the verl-agent README (torch 2.6+cu124, faiss-gpu 1.8.0). That faiss build has
# no sm_120 kernels, so the retriever runs on the 4090 (or on CPU); the 5090s stay on training.
source "$(dirname "$0")/lib_install.sh"
SAVE="${SEARCH_INDEX_DIR:-$DATA_DIR/searchR1}"

activate_env "${CONDA_ENV:-retriever}" 3.10
conda install -y numpy==1.26.4
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets pyserini huggingface_hub uvicorn fastapi
conda install -y -c pytorch -c nvidia faiss-gpu=1.8.0
clone_verl_agent

mkdir -p "$SAVE" && cd "$VERL_AGENT_DIR"
python examples/search/searchr1_download.py --local_dir "$SAVE"
if [[ ! -f "$SAVE/e5_Flat.index" ]]; then
  cat "$SAVE"/part_* > "$SAVE/e5_Flat.index" && rm -f "$SAVE"/part_*   # parts are another ~61 GB
fi
[[ -f "$SAVE/wiki-18.jsonl" ]] || gzip -d "$SAVE/wiki-18.jsonl.gz"

# Training/test parquet (needs verl from the main env) and a fixed stratified val subset.
set +u; conda activate "${MAIN_ENV:-verl-agent}"; set -u
python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir "$DATA_DIR/searchR1_processed_direct"
python "$BUILD_DIR/scripts/make_search_val_subset.py" --src "$DATA_DIR/searchR1_processed_direct/test.parquet" \
  --out "$DATA_DIR/searchR1_processed_direct/test_sub300.parquet" --per_source 300
log "done. Start the server with: conda activate retriever && scripts/start_retriever.sh"
