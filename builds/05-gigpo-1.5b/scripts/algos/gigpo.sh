# GiGPO: A = A^E + omega * A^S (paper Eq. 8), omega = 1, gamma = 0.95.
# Normalization follows the configs behind the headline numbers: ALFWorld "w/ std" (86.7%),
# WebShop "w/o std" (67.4%), search "w/ std" plus similarity-based anchor grouping (threshold 0.9).
# shellcheck shell=bash disable=SC2034
ALGO=(
  algorithm.adv_estimator=gigpo
  algorithm.gamma=0.95
  algorithm.gigpo.step_advantage_w=1.0
)
case "$ENV_NAME" in
  alfworld) ALGO+=(algorithm.gigpo.mode=mean_std_norm) ;;
  webshop)  ALGO+=(algorithm.gigpo.mode=mean_norm) ;;
  search)   ALGO+=(algorithm.gigpo.mode=mean_std_norm algorithm.gigpo.enable_similarity=True
                   algorithm.gigpo.similarity_thresh=0.9) ;;
esac
