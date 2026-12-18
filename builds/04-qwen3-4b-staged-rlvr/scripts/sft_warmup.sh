#!/usr/bin/env bash
# SFT warm-up: full fine-tuning of the patched Qwen3-4B-Base on ~6.5k formatted examples.
#
#   bash scripts/sft_warmup.sh            # both 5090s, ~1-2 h
#
# Memory: 4B params x 16 bytes (fp32 master + grads + Adam) = 64 GB, so on 2 x 32 GB the optimizer
# state is offloaded to the CPU. Needs ~80 GB of free system RAM; if you have less, set
# LORA_RANK=64 to do a LoRA warm-up instead (then merge the adapter in the export step).
#
# Output: $T4_MODELS/qwen3-4b-sft (HF format, chat template and stop tokens inherited from the base).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
T4_DATA="${T4_DATA:-$HOME/t4/data}"
T4_MODELS="${T4_MODELS:-$HOME/t4/models}"
T4_RUNS="${T4_RUNS:-$HOME/t4/runs}"
NGPU="${NGPU:-2}"
LORA_RANK="${LORA_RANK:-0}"
RUN="$T4_RUNS/SFT"
mkdir -p "$RUN"

# 2 epochs at a peak LR of 1e-5 with cosine decay: enough to learn formats, too little to move the
# model's reasoning much. Sequences are packed per GPU up to 8192 tokens (dynamic batch size).
torchrun --standalone --nproc_per_node="$NGPU" -m verl.trainer.sft_trainer \
  data.train_files="$T4_DATA/sft/train.parquet" \
  data.val_files="$T4_DATA/sft/val.parquet" \
  data.messages_key=messages \
  data.max_length=3072 \
  data.truncation=right \
  data.train_batch_size=64 \
  data.use_dynamic_bsz=true \
  data.max_token_len_per_gpu=8192 \
  model.path="$T4_MODELS/qwen3-4b-base-chatml" \
  model.enable_gradient_checkpointing=true \
  model.lora_rank="$LORA_RANK" \
  model.lora_alpha=64 \
  engine.param_offload=true \
  engine.optimizer_offload=true \
  engine.offload_policy=true \
  optim.lr=1e-5 \
  optim.lr_warmup_steps_ratio=0.05 \
  optim.lr_scheduler_type=cosine \
  optim.weight_decay=0.0 \
  trainer.total_epochs=2 \
  trainer.n_gpus_per_node="$NGPU" \
  trainer.project_name=t4-qwen3-4b-staged-rlvr \
  trainer.experiment_name=SFT \
  trainer.default_local_dir="$RUN/ckpt" \
  'trainer.logger=[console,file]' \
  trainer.test_freq=50 \
  trainer.save_freq=-1 \
  'checkpoint.save_contents=[model,hf_model]' \
  "$@" 2>&1 | tee -a "$RUN/train.log"

# The final step's HF export becomes the RL starting point.
LAST="$(ls -d "$RUN"/ckpt/global_step_* | sort -t_ -k3 -n | tail -1)"
rm -rf "$T4_MODELS/qwen3-4b-sft"
if [ -d "$LAST/huggingface" ]; then
  cp -r "$LAST/huggingface" "$T4_MODELS/qwen3-4b-sft"
else
  python -m verl.model_merger merge --backend fsdp --local_dir "$LAST" --target_dir "$T4_MODELS/qwen3-4b-sft"
fi
# hf_model exports copy the tokenizer, but re-apply the template + stop tokens to be safe
python "$HERE/scripts/prepare_base.py" --patch-only "$T4_MODELS/qwen3-4b-sft"
echo "SFT model ready: $T4_MODELS/qwen3-4b-sft"
