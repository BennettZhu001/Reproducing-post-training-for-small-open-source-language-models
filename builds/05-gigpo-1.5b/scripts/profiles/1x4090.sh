# 1x RTX 4090 48 GB (Ada sm_89). Single GPU, so no FSDP communication at all.
#   fp32 params + grads + Adam = 24.6 GB during the update; vLLM 0.40 * 48 GB = 19.2 GB during rollout.
#   Between rollouts, params + Adam (18.5 GB) stay resident next to vLLM: 18.5 + 19.2 + ~2 GB context = ~40 GB.
# shellcheck shell=bash disable=SC2034
N_GPUS=1
export CUDA_VISIBLE_DEVICES="$(pick_gpus '4090' 1)"
case "$ENV_NAME" in
  webshop|search) TRAIN_TOK=9216;  LOGP_TOK=18432 ;;
  *)              TRAIN_TOK=12288; LOGP_TOK=24576 ;;
esac
PROFILE=(
  trainer.n_gpus_per_node=$N_GPUS
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.40
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TRAIN_TOK
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$LOGP_TOK
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOGP_TOK
)
