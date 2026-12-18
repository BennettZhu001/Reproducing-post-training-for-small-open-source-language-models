# Shared settings and helpers for every script in builds/05-gigpo-1.5b. Source it, don't run it.
# shellcheck shell=bash

BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Pinned upstream. All configs, the ablation patch and the tests were checked against this commit.
VERL_AGENT_REPO="https://github.com/langfengQ/verl-agent.git"
VERL_AGENT_COMMIT="20bd331bdbc9026a5668e11362178e10ab7400c8"   # master, 2026-06-09

# Where things live on the GPU box (override any of these in your shell).
VERL_AGENT_DIR="${VERL_AGENT_DIR:-$HOME/work/verl-agent}"
DATA_DIR="${DATA_DIR:-$HOME/data}"                 # search-R1 data and the wiki index
RUNS_ROOT="${RUNS_ROOT:-$HOME/runs/gigpo-1.5b}"    # one folder per experiment: logs, checkpoints, data
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
SEED="${SEED:-0}"

log() { printf '[gigpo-1.5b] %s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# merge_overrides OVERRIDE... prints Hydra overrides one per line, deduplicated by key.
# The LAST value for a key wins, but the key keeps the position where it first appeared.
# Hydra refuses a key given twice, so recipe -> algo -> profile -> user layers must be merged.
merge_overrides() {
  local -A value=()
  local -a order=()
  local item key
  for item in "$@"; do
    [[ "$item" == *=* ]] || die "override without '=': $item"
    key="${item%%=*}"
    key="${key#+}"; key="${key#+}"   # treat +key / ++key like key for de-duplication
    [[ -v "value[$key]" ]] || order+=("$key")
    value[$key]="$item"
  done
  for key in "${order[@]}"; do printf '%s\n' "${value[$key]}"; done
}

# pick_gpus REGEX COUNT prints a comma-separated list of the first COUNT GPU indices whose name matches REGEX.
# Honours a preset GPUS variable (e.g. GPUS=0,1) and falls back to 0..COUNT-1 without nvidia-smi (dry runs).
pick_gpus() {
  local regex="$1" count="$2"
  if [[ -n "${GPUS:-}" ]]; then printf '%s' "$GPUS"; return; fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then seq -s, 0 $((count - 1)); return; fi
  local ids
  ids=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -E "$regex" | head -n "$count" | cut -d, -f1 | paste -sd, -)
  [[ $(tr ',' '\n' <<<"$ids" | grep -c .) -eq "$count" ]] || die "need $count GPU(s) matching /$regex/, found '${ids}'. Set GPUS=... to choose."
  printf '%s' "$ids"
}

# env_worker_cpus N_ENV_WORKERS N_GPUS prints the Ray CPU share for each environment actor.
# Upstream uses 0.1 CPU per actor, sized for big servers. ALFWorld/WebShop create train_bs*group + val_bs
# actors (256 for the paper recipe), so a 24-thread desktop cannot reserve 25.6 CPUs and Ray would hang
# with actors pending. Cap at 80% of the Ray CPU budget left after the GPU workers and the driver.
env_worker_cpus() {
  local n_workers="$1" n_gpus="$2" cpus
  cpus="${RAY_NUM_CPUS:-$(nproc)}"
  python3 - "$n_workers" "$n_gpus" "$cpus" <<'PY'
import math, sys
n_workers, n_gpus, cpus = map(int, sys.argv[1:])
share = min(0.1, 0.8 * (cpus - n_gpus - 2) / max(n_workers, 1))
share = math.floor(share * 1000) / 1000
if share <= 0:
    sys.exit(f"not enough CPUs ({cpus}) for {n_workers} env workers")
print(share)
PY
}

# require_module MODULE HINT fails early with a useful message if the active Python lacks MODULE.
require_module() {
  python3 -c "import $1" 2>/dev/null || die "python module '$1' not found in $(command -v python3). $2"
}

default_logger() {
  if [[ -n "${LOGGER:-}" ]]; then printf '%s' "$LOGGER"; return; fi
  if [[ -n "${WANDB_API_KEY:-}" ]] || grep -qs "api.wandb.ai" "$HOME/.netrc"; then
    printf '%s' "['console','wandb']"
  else
    printf '%s' "['console']"
  fi
}
