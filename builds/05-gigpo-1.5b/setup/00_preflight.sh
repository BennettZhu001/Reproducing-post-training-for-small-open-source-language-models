#!/usr/bin/env bash
# Read-only check of the GPU box before installing anything. Prints what it finds and what it implies.
#   bash setup/00_preflight.sh
set -uo pipefail
ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; }

echo "== GPUs"
if ! command -v nvidia-smi >/dev/null; then bad "nvidia-smi not found"; else
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader | sed 's/^/  /'
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if (( drv >= 570 )); then ok "driver $drv >= 570 (needed by CUDA 12.8 wheels and by RTX 50xx)"; else bad "driver $drv < 570: torch 2.8+cu128 and the 5090s need >= 570"; fi
  n5090=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 5090); n4090=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 4090)
  echo "  found ${n5090}x 5090, ${n4090}x 4090 on this host"
  (( n5090 >= 2 )) && ok "profile 2x5090 available (main runs)"
  (( n4090 >= 1 )) && ok "profile 1x4090 available (second run, or the search retriever)"
  echo "  topology (PIX/PXB/PHB/SYS = traffic crosses PCIe/host; NV# = NVLink):"
  nvidia-smi topo -m 2>/dev/null | head -6 | sed 's/^/    /'
fi

echo "== CPU / RAM / disk"
cpus=$(nproc); ram=$(free -g | awk '/Mem:/ {print $2}'); disk=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "  $cpus logical CPUs, ${ram} GB RAM, ${disk} GB free under $HOME"
(( cpus >= 16 )) && ok "CPUs: enough for 256 env actors at <=0.05 CPU each" || warn "few CPUs: env actors will get a tiny CPU share; rollouts will be env-bound"
(( ram >= 96 )) && ok "RAM >= 96 GB" || warn "RAM < 96 GB: measure per-actor RSS in the smoke test (scripts/ram_per_env_worker.sh) before a full run"
(( ram >= 128 )) || warn "RAM < 128 GB: the CPU fallback for the search index (61 GB fp32) will not fit next to training"
(( disk >= 400 )) && ok "disk >= 400 GB" || warn "disk < 400 GB. Budget (docs/hardware_plan.md): conda envs ~30 GB, WebShop data+indexes ~15 GB, wiki e5 index+corpus ~80 GB (~140 GB while concatenating), FSDP checkpoints ~37 GB per run with 2 kept"

echo "== Software"
command -v conda >/dev/null && ok "conda $(conda --version | cut -d' ' -f2)" || bad "conda not found (install Miniforge)"
command -v git >/dev/null && ok "git" || bad "git not found"
command -v java >/dev/null && ok "java: $(java -version 2>&1 | head -1)" || warn "no system java (fine: the WebShop env installs openjdk=11 from conda-forge)"
command -v gcc >/dev/null && ok "gcc $(gcc -dumpversion)" || warn "gcc missing (only needed if flash-attn must build from source)"

echo "== Network"
for h in huggingface.co github.com download.pytorch.org drive.google.com; do
  if curl -s -m 8 -o /dev/null "https://$h"; then ok "$h reachable"; else warn "$h not reachable"; fi
done
