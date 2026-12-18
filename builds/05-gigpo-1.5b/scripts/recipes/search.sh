# Search-augmented QA recipe = paper Appendix E.1 (search) + upstream examples/gigpo_trainer/run_search.sh.
# The paper only reports Qwen2.5-3B (4xH100) and 7B (8xH100), each for 200 iterations. Running it with
# MODEL=Qwen/Qwen2.5-1.5B-Instruct (the default here) is an extension with no published target.
# Needs a running retrieval server (scripts/start_retriever.sh) and data from setup/03_install_retriever.sh.
# shellcheck shell=bash disable=SC2034
TRAIN_BS=256
GROUP_N=5
VAL_BS=512
REQUIRED_MODULE=alfworld   # same conda env as ALFWorld; the search client lives in agent_system
ENV_USES_RAY_ACTORS=0       # search envs run in a thread pool, not as Ray actors
CONDA_HINT="conda activate verl-agent   (setup/01_install_verl_agent.sh)"
PROJECT=gigpo15b_search
SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
SEARCH_DATA="${SEARCH_DATA:-$DATA_DIR/searchR1_processed_direct}"

prepare_data() {
  [[ -f "$SEARCH_DATA/train.parquet" ]] || die "missing $SEARCH_DATA/train.parquet; run setup/03_install_retriever.sh"
  curl -s -m 10 -X POST "$SEARCH_URL" -H 'Content-Type: application/json' \
    -d '{"query":"who wrote hamlet","topk":1}' >/dev/null \
    || die "retriever not reachable at $SEARCH_URL; start it with scripts/start_retriever.sh"
}

RECIPE=(
  data.train_files="$SEARCH_DATA/train.parquet"
  data.val_files="$SEARCH_DATA/test.parquet"
  data.train_batch_size=$TRAIN_BS
  data.val_batch_size=$VAL_BS
  data.max_prompt_length=4096
  data.max_response_length=512
  data.filter_overlong_prompts=True
  data.truncation=left
  data.return_raw_chat=True
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1
  actor_rollout_ref.actor.ppo_mini_batch_size=512
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.use_invalid_action_penalty=True
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.01
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  algorithm.use_kl_in_reward=False
  env.env_name=search
  env.seed=$SEED
  env.max_steps=4
  env.history_length=4           # full history for 4 turns
  env.rollout.n=$GROUP_N
  env.search.search_url="$SEARCH_URL"
  trainer.critic_warmup=0
  trainer.nnodes=1
  trainer.save_freq=50
  trainer.test_freq=50
  trainer.total_epochs=1
  trainer.total_training_steps=200   # paper: 200 iterations (upstream script runs 1 full epoch instead)
  trainer.val_before_train=False
)
