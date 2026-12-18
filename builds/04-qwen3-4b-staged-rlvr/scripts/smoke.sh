#!/usr/bin/env bash
# Smoke test before the real grid (~30-45 min). Runs 3 training steps of A0 (math) on 5090 #0 and
# I0 (IF) on 5090 #1 AT THE SAME TIME, in a separate runs dir, and checks the four things the grid
# silently depends on:
#
#   1. two private Ray instances coexist on one machine (each run gets its own /tmp/ray_t4_<run>)
#   2. LoRA training + vLLM fit in 32 GB at gpu_memory_utilization 0.6 (peak memory is logged)
#   3. the custom reward runs inside verl for math and IF, on train and validation batches
#   4. real seconds per step, which analysis/budget.py --measured turns into the schedule
#
# Then exports A0's last checkpoint (LoRA adapter + merged model), which stage 2 of the staged runs
# and the eval daemon both need.
#
#   bash scripts/smoke.sh                 # GPUs 0 and 1
#   SMOKE_FULL=1 bash scripts/smoke.sh    # also 2 steps of R0 (full fine-tuning on both GPUs)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export T4_RUNS="${T4_SMOKE_RUNS:-$HOME/t4/smoke}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
mkdir -p "$T4_RUNS"
rm -rf "$T4_RUNS/A0" "$T4_RUNS/I0" "$T4_RUNS/R0"

# Last value wins in Hydra, so these override the grid's own settings for the smoke test only.
EXTRA=(trainer.total_training_steps=3 trainer.test_freq=3 trainer.save_freq=3 data.val_max_samples=48)

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -l 5 > "$T4_RUNS/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

echo "[smoke] A0 on GPU $GPU_A and I0 on GPU $GPU_B, concurrently"
python "$HERE/scripts/launch.py" run A0 --gpus "$GPU_A" -- "${EXTRA[@]}" > "$T4_RUNS/A0.smoke.log" 2>&1 &
PA=$!
sleep 20  # stagger start-up so the two vLLM engines do not profile memory at the same instant
python "$HERE/scripts/launch.py" run I0 --gpus "$GPU_B" -- "${EXTRA[@]}" > "$T4_RUNS/I0.smoke.log" 2>&1 &
PB=$!
FAIL=0
wait $PA || { echo "[smoke] A0 FAILED: tail $T4_RUNS/A0.smoke.log"; FAIL=1; }
wait $PB || { echo "[smoke] I0 FAILED: tail $T4_RUNS/I0.smoke.log"; FAIL=1; }

if [ "${SMOKE_FULL:-0}" = 1 ] && [ $FAIL = 0 ]; then
  echo "[smoke] R0 (full fine-tuning) on GPUs $GPU_A,$GPU_B"
  python "$HERE/scripts/launch.py" run R0 --gpus "$GPU_A,$GPU_B" -- trainer.total_training_steps=2 trainer.test_freq=2 trainer.save_freq=-1 data.val_max_samples=48 \
    > "$T4_RUNS/R0.smoke.log" 2>&1 || { echo "[smoke] R0 FAILED: tail $T4_RUNS/R0.smoke.log"; FAIL=1; }
fi
kill $SMI 2>/dev/null || true

echo
echo "[smoke] peak GPU memory (MiB):"
awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0 > peak[$1]) peak[$1]=$3+0; name[$1]=$2} END {for (i in peak) print "  GPU " i " (" name[i] "): " peak[i]}' "$T4_RUNS/gpu_mem.csv"

for R in A0 I0; do
  M="$T4_RUNS/$R/metrics.jsonl"
  if [ -s "$M" ]; then
    python - "$M" "$R" <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
keys = ["timing_s/step", "timing_s/gen", "timing_s/update_actor", "response_length/mean", "response_length/clip_ratio", "critic/score/mean"]
print(f"[smoke] {sys.argv[2]}")
for r in recs:
    d = r["data"]
    shown = ", ".join(f"{k.split('/')[-1] if k != 'critic/score/mean' else 'reward'}={d[k]:.3g}" for k in keys if k in d)
    val = {k: round(v, 3) for k, v in d.items() if k.startswith("val-core/")}
    print(f"  step {r['step']}: {shown} {val if val else ''}")
EOF
  fi
done

[ $FAIL = 0 ] || exit 1
echo
echo "[smoke] exporting A0 (adapter + merged model)"
python "$HERE/scripts/export_ckpt.py" A0 --steps final
python "$HERE/analysis/budget.py" --measured
echo "[smoke] OK. Real runs go to \$T4_RUNS (default ~/t4/runs); this test wrote only to $T4_RUNS."
