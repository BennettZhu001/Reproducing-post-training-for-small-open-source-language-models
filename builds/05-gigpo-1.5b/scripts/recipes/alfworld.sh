# ALFWorld recipe = paper Appendix E.1 + upstream examples/gigpo_trainer/run_alfworld.sh (Qwen2.5-1.5B, 2xH100).
# Only knobs that change the learning problem live here. Memory and parallelism knobs are in profiles/.
# shellcheck shell=bash disable=SC2034
TRAIN_BS=16          # episode groups per iteration (distinct games)
GROUP_N=8            # rollouts per group, so 128 trajectories per iteration
VAL_BS=128           # validation episodes per test round (one per val env, sampled from valid_seen)
VAL_ROWS=128         # rows in the placeholder val parquet (1 val batch)
REQUIRED_MODULE=alfworld
CONDA_HINT="conda activate verl-agent   (setup/01_install_verl_agent.sh)"
PROJECT=gigpo15b_alfworld
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"   # where alfworld-download -f puts the games

prepare_data() {  # the parquet only sets modality and batch count; tasks come from the env itself
  python3 -m examples.data_preprocess.prepare --mode text --local_dir "$RUN_DIR/data" \
    --train_data_size "$TRAIN_BS" --val_data_size "$VAL_ROWS"
}

RECIPE=(
  data.train_files="$RUN_DIR/data/text/train.parquet"
  data.val_files="$RUN_DIR/data/text/test.parquet"
  data.train_batch_size=$TRAIN_BS
  data.val_batch_size=$VAL_BS
  data.max_prompt_length=2048
  data.max_response_length=512
  data.filter_overlong_prompts=True
  data.truncation=error
  data.return_raw_chat=True
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.ppo_mini_batch_size=256          # step-samples per optimizer step
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32  # also sets adjust_batch's padding divisor
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.01
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.use_invalid_action_penalty=True
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4
  actor_rollout_ref.rollout.val_kwargs.do_sample=True
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  algorithm.use_kl_in_reward=False
  env.env_name=alfworld/AlfredTWEnv
  env.seed=$SEED
  env.max_steps=50
  env.history_length=2
  env.rollout.n=$GROUP_N
  trainer.critic_warmup=0
  trainer.nnodes=1
  trainer.test_freq=5
  trainer.total_epochs=150       # 1 batch per epoch, so 150 iterations (paper)
  trainer.val_before_train=True
)
