#!/usr/bin/env bash
# Start the Search-R1 dense retriever (e5-base-v2 + flat inner-product index over the 21M-passage
# 2018 Wikipedia) used by the search recipe. Run inside the `retriever` conda env.
#
#   GPUS=<4090 index> scripts/start_retriever.sh            # faiss-gpu, fp16 index (~32 GB) on the 4090
#   RETRIEVER_DEVICE=cpu scripts/start_retriever.sh         # faiss-cpu, fp32 index (~61 GB of RAM)
#
# Why the 4090: the fp16 index needs 21M x 768 x 2 B = 32 GB, which fits in 48 GB with the e5 encoder
# and leaves the two 5090s free for training. Each request scans the whole index (flat search, one query
# per request), so expect ~30 ms per query on the 4090 (bandwidth-bound) and far more on CPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SAVE="${SEARCH_INDEX_DIR:-$DATA_DIR/searchR1}"
PORT="${PORT:-8000}"
[[ -f "$SAVE/e5_Flat.index" && -f "$SAVE/wiki-18.jsonl" ]] || die "index/corpus missing in $SAVE (setup/03_install_retriever.sh)"
require_module faiss "conda activate retriever   (setup/03_install_retriever.sh)"
ARGS=(--index_path "$SAVE/e5_Flat.index" --corpus_path "$SAVE/wiki-18.jsonl" --topk 3
      --retriever_name e5 --retriever_model intfloat/e5-base-v2 --port "$PORT")
if [[ "${RETRIEVER_DEVICE:-gpu}" == gpu ]]; then
  export CUDA_VISIBLE_DEVICES="$(pick_gpus '4090' 1)"
  ARGS+=(--faiss_gpu)
fi
LOG="${RETRIEVER_LOG:-$HOME/retrieval_server.log}"
log "retriever on ${CUDA_VISIBLE_DEVICES:-cpu}, port $PORT, log $LOG (stdout to a file: upstream saw latency spikes when printing to a terminal)"
cd "$VERL_AGENT_DIR"
exec python examples/search/retriever/retrieval_server.py "${ARGS[@]}" > "$LOG" 2>&1
