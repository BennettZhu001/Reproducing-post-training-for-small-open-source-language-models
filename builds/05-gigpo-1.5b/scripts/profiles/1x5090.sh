# 1x RTX 5090 32 GB. Fits 1.5B only with the optimizer offloaded to CPU during rollout and update
# (24.6 GB of fp32 state > what is left next to activations). Use it for smoke tests and evals, not full runs.
# shellcheck shell=bash disable=SC2034
N_GPUS=1
export CUDA_VISIBLE_DEVICES="$(pick_gpus '5090' 1)"
PROFILE=(
  trainer.n_gpus_per_node=$N_GPUS
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384
)
