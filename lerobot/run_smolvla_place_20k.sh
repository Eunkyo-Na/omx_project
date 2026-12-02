#!/usr/bin/env bash
set -euo pipefail

export WANDB_DIR=/workspace/lerobot/wandb
export HF_HOME=/root/.cache/huggingface

exec lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.empty_cameras=2 \
  --policy.push_to_hub=false \
  --dataset.repo_id=happy/omx_place_held_block_front_50ep_20260803 \
  --dataset.root=/workspace/lerobot/datasets/omx_place_held_block_front_50ep_20260803 \
  --dataset.video_backend=pyav \
  --rename_map='{"observation.images.cam":"observation.images.camera1"}' \
  --batch_size=2 \
  --steps=20000 \
  --output_dir=/workspace/lerobot/outputs/train/smolvla_place_front_20260804 \
  --job_name=smolvla_place_front_50ep_20k \
  --wandb.enable=true \
  --wandb.project=smolvla-rgb-blocks \
  --wandb.entity=chaeeunshin-lab \
  --save_checkpoint=true \
  --save_freq=2000 \
  --log_freq=20
