#!/usr/bin/env bash
# Run ON THE MAC STUDIO. Qwen3-Embedding-8B on MPS + the 100K-doc BrowseComp-Plus matrix.
# Uses FoldAgent's precomputed corpus embeddings (same encoder, so its scores are comparable).
# The pickle comes from the HF dataset miaolu3/browsecomp-plus (Miao Lu); pickle runs code on
# load, so only use that trusted source, or build your own .npy with --build (hours on MPS,
# ~3 h on the 4090).
set -euo pipefail
cd "$(dirname "$0")/.."
PKL="${PKL:-$HOME/.cache/bcplus/corpus_embeddings.pkl}"
if [[ ! -f "$PKL" ]]; then
  mkdir -p "$(dirname "$PKL")"
  python -c "from huggingface_hub import hf_hub_download as d; import shutil,sys; shutil.copy(d('miaolu3/browsecomp-plus','corpus_embeddings.pkl',repo_type='dataset'), sys.argv[1])" "$PKL"
fi
exec python -m ctxmgmt.search_server --device mps --embeddings-pkl "$PKL" --port "${PORT:-8000}" "$@"
