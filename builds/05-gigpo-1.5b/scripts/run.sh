#!/usr/bin/env bash
# Launch one GiGPO/GRPO run with verl-agent.
#
#   scripts/run.sh <env> <algo> <profile> [extra Hydra overrides...]
#     env     : alfworld | webshop | search          -> scripts/recipes/<env>.sh  (paper hyperparameters)
#     algo    : gigpo | grpo                         -> scripts/algos/<algo>.sh   (advantage estimator)
#     profile : 2x5090 | 1x4090 | 1x5090 | smoke     -> scripts/profiles/<p>.sh   (memory/parallelism only)
#   Layers merge in that order, then your extra overrides; the last value for a key wins.
#
# Environment variables: SEED (env seed, default 0), MODEL, EXP_NAME, RUNS_ROOT, VERL_AGENT_DIR, GPUS,
#   RAY_NUM_CPUS (CPU budget when two runs share a machine), LOGGER, SMOKE=1 (tiny problem), DRY_RUN=1
#   (print the merged command and exit), VLLM_ATTENTION_BACKEND (default XFORMERS as upstream).
#
# Re-running the same command resumes from the newest checkpoint in $RUNS_ROOT/$EXP_NAME/ckpt.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ $# -ge 3 ]] || { sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 1; }
ENV_NAME="$1"; ALGO_NAME="$2"; PROFILE_NAME="$3"; shift 3
USER_OVERRIDES=("$@")
for f in "recipes/$ENV_NAME" "algos/$ALGO_NAME" "profiles/$PROFILE_NAME"; do
  [[ -f "$BUILD_DIR/scripts/$f.sh" ]] || die "unknown ${f%%/*}: ${f#*/} (see scripts/${f%%/*}/)"
done

SMOKE="${SMOKE:-0}"
source "$BUILD_DIR/scripts/profiles/$PROFILE_NAME.sh"   # sets N_GPUS, CUDA_VISIBLE_DEVICES, PROFILE; smoke sets SMOKE=1

MODEL_TAG="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')"
SUFFIX=""; [[ "$SMOKE" == 1 && "$PROFILE_NAME" != smoke ]] && SUFFIX="_smoke"
EXP_NAME="${EXP_NAME:-${ENV_NAME}_${ALGO_NAME}_${MODEL_TAG}_${PROFILE_NAME}_s${SEED}${SUFFIX}}"
RUN_DIR="$RUNS_ROOT/$EXP_NAME"

source "$BUILD_DIR/scripts/recipes/$ENV_NAME.sh"
source "$BUILD_DIR/scripts/algos/$ALGO_NAME.sh"

SMOKE_OVERRIDES=()
if [[ "$SMOKE" == 1 ]]; then
  TRAIN_BS=2; GROUP_N=2; VAL_BS=4; VAL_ROWS=4
  SMOKE_OVERRIDES=(
    data.train_batch_size=2 data.val_batch_size=4 env.rollout.n=2
    actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    trainer.test_freq=1 trainer.save_freq=2 trainer.max_actor_ckpt_to_keep=1 trainer.val_before_train=True
  )
  case "$ENV_NAME" in
    alfworld) SMOKE_OVERRIDES+=(env.max_steps=4 trainer.total_epochs=2) ;;
    webshop)  SMOKE_OVERRIDES+=(env.max_steps=3 trainer.total_epochs=2) ;;
    search)   SMOKE_OVERRIDES+=(env.max_steps=2 trainer.total_training_steps=2
                                data.val_files="$RUN_DIR/data/search_val_smoke.parquet") ;;
  esac
fi

# Ray CPU share per env actor. ALFWorld/WebShop run one Ray actor per env; search uses a thread pool.
ENV_CPUS=0.1
if [[ "${ENV_USES_RAY_ACTORS:-1}" == 1 ]]; then
  ENV_CPUS="$(env_worker_cpus $(( TRAIN_BS * GROUP_N + VAL_BS )) "$N_GPUS")" || die "CPU budget check failed"
fi

COMMON=(
  env.resources_per_worker.num_cpus="$ENV_CPUS"
  trainer.logger="$(default_logger)"
  trainer.project_name="$PROJECT"
  trainer.experiment_name="$EXP_NAME"
  trainer.default_local_dir="$RUN_DIR/ckpt"
  trainer.save_freq=25                 # upstream: -1. A multi-day home run needs restart points.
  trainer.max_actor_ckpt_to_keep=2     # ~18.5 GB per 1.5B checkpoint (fp32 params + Adam)
  trainer.resume_mode=auto
)
[[ -n "${RAY_NUM_CPUS:-}" ]] && COMMON+=(ray_init.num_cpus="$RAY_NUM_CPUS")

# Precedence (low -> high): common defaults, recipe, algorithm, hardware profile, smoke overlay, your overrides.
mapfile -t MERGED < <(merge_overrides "${COMMON[@]}" "${RECIPE[@]}" "${ALGO[@]}" "${PROFILE[@]}" \
                                      "${SMOKE_OVERRIDES[@]}" "${USER_OVERRIDES[@]}")
[[ ${#MERGED[@]} -gt 0 ]] || die "override merge failed"

export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND-XFORMERS}"
[[ -z "$VLLM_ATTENTION_BACKEND" ]] && unset VLLM_ATTENTION_BACKEND
export RAY_ADDRESS="${RAY_ADDRESS:-local}"   # always start a private Ray instance, so two runs on one box don't collide
export HYDRA_FULL_ERROR=1

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%s RUN_DIR=%s\npython3 -m verl.trainer.main_ppo \\\n' "$CUDA_VISIBLE_DEVICES" "$RUN_DIR"
  printf '    %q \\\n' "${MERGED[@]}"; echo; exit 0
fi

[[ -d "$VERL_AGENT_DIR/verl" ]] || die "verl-agent not found at $VERL_AGENT_DIR (run setup/01_install_verl_agent.sh or set VERL_AGENT_DIR)"
require_module verl "$CONDA_HINT"
require_module "$REQUIRED_MODULE" "$CONDA_HINT"
mkdir -p "$RUN_DIR"
cd "$VERL_AGENT_DIR"

if [[ "$SMOKE" == 1 && "$ENV_NAME" == search ]]; then
  python3 "$BUILD_DIR/scripts/make_search_val_subset.py" --src "$SEARCH_DATA/test.parquet" \
    --out "$RUN_DIR/data/search_val_smoke.parquet" --per_source 1
fi
prepare_data

{ # provenance: exactly what ran, against which code
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "gpus: $CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  echo "verl-agent: $(git -C "$VERL_AGENT_DIR" rev-parse HEAD) (pinned $VERL_AGENT_COMMIT)"
  git -C "$VERL_AGENT_DIR" diff --stat | tail -1
  echo "build: $(git -C "$BUILD_DIR" rev-parse --short HEAD 2>/dev/null || echo n/a)"
  echo "python: $(command -v python3)"; python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)' 2>/dev/null || true
  echo "command:"; printf '  %q\n' python3 -m verl.trainer.main_ppo "${MERGED[@]}"
} > "$RUN_DIR/provenance.txt"
python3 -m pip freeze > "$RUN_DIR/pip_freeze.txt" 2>/dev/null || true
[[ "$(git -C "$VERL_AGENT_DIR" rev-parse HEAD)" == "$VERL_AGENT_COMMIT" ]] \
  || log "WARNING: verl-agent is not at the pinned commit $VERL_AGENT_COMMIT"

log "run dir: $RUN_DIR  (console log: $RUN_DIR/console.log)"
python3 -m verl.trainer.main_ppo "${MERGED[@]}" 2>&1 | tee -a "$RUN_DIR/console.log"
