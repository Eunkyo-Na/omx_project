#!/bin/bash
set -e

cd /opt/lerobot

export WANDB_DIR=/workspace/lerobot/wandb
mkdir -p "$WANDB_DIR"
mkdir -p /workspace/lerobot/logs

lerobot-train \
  --dataset.repo_id=happy/omx_pick_rgb_blocks_150ep_20260803 \
  --dataset.root=/workspace/lerobot/datasets/omx_pick_rgb_blocks_150ep_20260803 \
  --policy.path=lerobot/xvla-base \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.action_mode=auto \
  --policy.max_action_dim=20 \
  --policy.empty_cameras=2 \
  --policy.freeze_vision_encoder=false \
  --policy.freeze_language_encoder=false \
  --policy.train_policy_transformer=true \
  --policy.train_soft_prompts=true \
  --rename_map='{"observation.images.cam":"observation.images.image"}' \
  --output_dir=/workspace/lerobot/outputs/train/xvla_rgb_blocks_20260907 \
  --job_name=xvla_rgb_blocks_20260907 \
  --steps=20000 \
  --batch_size=1 \
  --seed=42 \
  --save_freq=2000 \
  --wandb.enable=true \
  --wandb.project=omx_vla_compare \
  --wandb.entity=chaeeunshin-lab \
  --policy.push_to_hub=false
