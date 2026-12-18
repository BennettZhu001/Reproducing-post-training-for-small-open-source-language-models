# Smoke test on ONE GPU of any kind (first visible, or GPUS=<idx>): same code path, tiny problem, ~5-15 min.
# Checks install, kernels, env workers, the checkpoint save path and validation. Says nothing about learning.
# Optimizer offload keeps it inside 32 GB. To smoke-test the 2-GPU FSDP/NCCL path instead:
#   SMOKE=1 scripts/run.sh <env> <algo> 2x5090
# shellcheck shell=bash disable=SC2034
N_GPUS=1
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
SMOKE=1
PROFILE=(
  trainer.n_gpus_per_node=1
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384
)
