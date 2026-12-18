#!/usr/bin/env bash
# VIRST Stage 3: propagation (anchors + propagation frames segmented with SAM2 memory).
# Starts from the Stage 2 checkpoint.
#
# Usage:
#   STAGE2_CHECKPOINT=/path/to/stage2/epochXX.pth bash scripts/train_stage3.sh
#
# Optional environment variables:
#   NUM_GPUS (default 8), GPU_IDS (e.g. 0,1,2,3; overrides NUM_GPUS), OUTPUT_DIR (default ./output),
#   RUN_NAME, USE_WANDB (default False), VIDEOCHAT_CHECKPOINT, SAM2_CHECKPOINT
# Extra arguments are appended to the train.py command and override the defaults below,
#   e.g. bash scripts/train_stage3.sh --steps_per_epoch 32 --num_train_epochs 1
set -euo pipefail

NUM_GPUS="${NUM_GPUS:-8}"
GPU_IDS="${GPU_IDS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
RUN_NAME="${RUN_NAME:-stage3}"
USE_WANDB="${USE_WANDB:-False}"
VIDEOCHAT_CHECKPOINT="${VIDEOCHAT_CHECKPOINT:-checkpoints/videochat}"
SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-checkpoints/sam2.1_hiera_large.pt}"
STAGE2_CHECKPOINT="${STAGE2_CHECKPOINT:?set STAGE2_CHECKPOINT to the Stage 2 checkpoint (.pth)}"
MASTER_PORT="${MASTER_PORT:-$((10000 + RANDOM % 50000))}"

export TOKENIZERS_PARALLELISM=false

# deepspeed ignores CUDA_VISIBLE_DEVICES when --num_gpus is given, so GPUs are picked with --include.
if [[ -n "${GPU_IDS}" ]]; then
    GPU_ARGS=(--include "localhost:${GPU_IDS}")
else
    GPU_ARGS=(--num_gpus "${NUM_GPUS}")
fi

deepspeed "${GPU_ARGS[@]}" --master_port "${MASTER_PORT}" train.py \
    --stage 3 \
    --model_checkpoint "${STAGE2_CHECKPOINT}" \
    --learning_rate 1e-5 \
    --num_train_epochs 240 \
    --initial_seg_fusion True \
    --keyframe_scheme random \
    --videochat_checkpoint "${VIDEOCHAT_CHECKPOINT}" \
    --sam2_checkpoint "${SAM2_CHECKPOINT}" \
    --tokenizer model/videochat \
    --version qwen_2 \
    --output_dir "${OUTPUT_DIR}" \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --mm_patch_merge_type spatial_nopad \
    --mm_newline_position nothing \
    --bf16 True \
    --local_num_frames 4 \
    --mm_local_num_frames 4 \
    --vision_encode_type video_image \
    --image_aspect_ratio anyres_nopad \
    --image_grid_pinpoints "(1x1),...,(6x6)" \
    --batch_size_per_device 1 \
    --gradient_accumulation_steps 16 \
    --weight_decay 0.01 \
    --ce_loss_weight 1.0 \
    --bce_loss_weight 1.0 \
    --dice_loss_weight 1.0 \
    --iou_loss_weight 0.05 \
    --occ_loss_weight 0.05 \
    --steps_per_epoch 1500 \
    --num_classes_per_sample 1 \
    --seg_image_length 32 \
    --num_seg_keyframes 3 \
    --seg_image_size 1024 \
    --logging_steps 100 \
    --valid_epochs 10 \
    --wandb "${USE_WANDB}" \
    --wandb_train_name "${RUN_NAME}" \
    "$@"
