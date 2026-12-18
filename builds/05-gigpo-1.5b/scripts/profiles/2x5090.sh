# 2x RTX 5090 (32 GB, Blackwell sm_120, no NVLink/P2P). Systems knobs only: nothing here changes the objective.
#
# Memory plan per GPU for Qwen2.5-1.5B (details in docs/hardware_plan.md):
#   FSDP shard of fp32 params + grads + Adam m,v = 1.54B * 16 B / 2 GPUs = 12.3 GB during the update
#   vLLM during rollout: 0.45 * 32 GB = 14.4 GB (3.1 GB bf16 weights + KV cache, about 28 KB/token)
#   vLLM sleeps (weights offloaded, KV freed) during the update, so the two phases don't stack.
# Rollout uses TP=1: two independent vLLM replicas. TP=2 would all-reduce over PCIe through host
# memory twice per layer per decode step, for a model that already fits on one card.
# shellcheck shell=bash disable=SC2034
N_GPUS=2
export CUDA_VISIBLE_DEVICES="$(pick_gpus '5090' 2)"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"   # GeForce cards have no P2P; avoid NCCL probing hangs
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
case "$ENV_NAME" in
  webshop|search) TRAIN_TOK=8192;  LOGP_TOK=16384 ;;   # >= max_prompt+max_response = 4608
  *)              TRAIN_TOK=10240; LOGP_TOK=20480 ;;   # >= 2560
esac
PROFILE=(
  trainer.n_gpus_per_node=$N_GPUS
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TRAIN_TOK
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$LOGP_TOK
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOGP_TOK
)
