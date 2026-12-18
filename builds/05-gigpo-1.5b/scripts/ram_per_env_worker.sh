#!/usr/bin/env bash
# Measure host RAM held by verl-agent env actors while a run is live, and project it to the paper recipe.
#   scripts/ram_per_env_worker.sh [pattern=AlfworldWorker|WebshopWorker]
# Run it during a smoke test (4 + 4 actors) to learn the per-actor cost before launching 256 of them.
set -euo pipefail
PATTERN="${1:-AlfworldWorker|WebshopWorker}"
mapfile -t PIDS < <(pgrep -f "ray::($PATTERN)" || true)
[[ ${#PIDS[@]} -gt 0 ]] || { echo "no live actors matching /ray::($PATTERN)/"; exit 1; }
KB=$(ps -o rss= -p "$(IFS=,; echo "${PIDS[*]}")" | awk '{s+=$1} END {print s}')
python3 - "$KB" "${#PIDS[@]}" <<'PY'
import sys
kb, n = int(sys.argv[1]), int(sys.argv[2])
per = kb / n / 1024 ** 2
print(f"{n} env actors, {kb/1024**2:.1f} GB RSS total, {per:.2f} GB each (upper bound: shared pages count once per process)")
print(f"paper recipe (16 x 8 train + 128 val = 256 actors): ~{256 * per:.0f} GB of host RAM for envs alone")
PY
free -g | head -2
