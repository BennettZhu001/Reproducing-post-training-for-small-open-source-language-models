# WebShop recipe = paper Appendix E.1 + upstream examples/gigpo_trainer/run_webshop.sh (Qwen2.5-1.5B, 2xH100).
# Upstream env defaults are kept: env.webshop.use_small=True (1,000-product file) and human_goals=False
# (synthetic goals). Training goals are idx 500+, test goals idx 0-499.
# shellcheck shell=bash disable=SC2034
TRAIN_BS=16
GROUP_N=8
VAL_BS=128
VAL_ROWS=256         # 2 val batches, so 256 test goals per test round (as upstream)
REQUIRED_MODULE=web_agent_site
CONDA_HINT="conda activate verl-agent-webshop   (setup/02_install_webshop.sh)"
PROJECT=gigpo15b_webshop
ulimit -u 65536 2>/dev/null || log "could not raise ulimit -u (upstream sets 65536); continuing"
export PYTHONPATH="$VERL_AGENT_DIR/agent_system/environments/env_package/webshop/webshop${PYTHONPATH:+:$PYTHONPATH}"

prepare_data() {
  python3 -m examples.data_preprocess.prepare --mode text --local_dir "$RUN_DIR/data" \
    --train_data_size "$TRAIN_BS" --val_data_size "$VAL_ROWS"
}

RECIPE=(
  data.train_files="$RUN_DIR/data/text/train.parquet"
  data.val_files="$RUN_DIR/data/text/test.parquet"
  data.train_batch_size=$TRAIN_BS
  data.val_batch_size=$VAL_BS
  data.max_prompt_length=4096
  data.max_response_length=512
  data.filter_overlong_prompts=True
  data.truncation=error
  data.return_raw_chat=True
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.ppo_mini_batch_size=64
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.01
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.use_invalid_action_penalty=True
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4
  actor_rollout_ref.rollout.val_kwargs.do_sample=True
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  algorithm.use_kl_in_reward=False
  env.env_name=Webshop
  env.seed=$SEED
  env.max_steps=15
  env.history_length=2
  env.rollout.n=$GROUP_N
  trainer.critic_warmup=0
  trainer.nnodes=1
  trainer.test_freq=5
  trainer.total_epochs=150
  trainer.val_before_train=True
)
