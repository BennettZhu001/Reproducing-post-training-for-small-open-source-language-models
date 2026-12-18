# GRPO baseline as implemented in verl-agent: the episode advantage (std-normalized), broadcast to every step.
# Identity checked in tests/: GiGPO with step_advantage_w=0 and mode=mean_std_norm gives bitwise the same advantages.
# shellcheck shell=bash disable=SC2034
ALGO=(
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo=True
)
