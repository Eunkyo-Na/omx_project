#!/usr/bin/env bash
set -euo pipefail

IMAGE="${LEROBOT_DOCKER_IMAGE:-lerobot-omx-rollout:jp6}"
ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM1}"
CAMERA_PORT="${CAMERA_PORT:-/dev/video0}"
DISPLAY_DATA="${DISPLAY_DATA:-true}"
MODEL="${MODEL:-/mnt/t500/robot_learning/lerobot_051/outputs/train/smolvla_rgb_blocks_20260803/checkpoints/020000/pretrained_model}"

for device in "$ROBOT_PORT" "$CAMERA_PORT"; do
    if [[ ! -e "$device" ]]; then
        echo "장치를 찾을 수 없습니다: $device" >&2
        exit 1
    fi
done

if docker info >/dev/null 2>&1; then
    DOCKER=(docker)
else
    DOCKER=(sudo docker)
fi

docker_args=(
    run -it --rm
    --runtime=nvidia
    --network=host
    --ipc=host
    --shm-size=8g
    --privileged
    -v /dev:/dev
    -v /mnt/t500/robot_learning:/mnt/t500/robot_learning
    -v /mnt/t500/robot_learning/hf_cache:/root/.cache/huggingface
    -w /mnt/t500/robot_learning/lerobot_051
)

if [[ "$DISPLAY_DATA" == "true" ]]; then
    if [[ -z "${DISPLAY:-}" || ! -d /tmp/.X11-unix ]]; then
        echo "DISPLAY를 사용할 수 없습니다. DISPLAY_DATA=false로 실행하세요." >&2
        exit 1
    fi
    if command -v xhost >/dev/null 2>&1; then
        xhost +si:localuser:root >/dev/null
        trap 'xhost -si:localuser:root >/dev/null 2>&1 || true' EXIT
    fi
    docker_args+=(
        -e "DISPLAY=$DISPLAY"
        -e QT_X11_NO_MITSHM=1
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw
    )
fi

"${DOCKER[@]}" "${docker_args[@]}" "$IMAGE" \
    lerobot-rollout \
    --strategy.type=base \
    --robot.type=omx_follower \
    --robot.port="$ROBOT_PORT" \
    --robot.id=omx_follower_arm \
    --robot.cameras="{camera1: {type: opencv, index_or_path: $CAMERA_PORT, width: 640, height: 480, fps: 15}}" \
    --policy.path="$MODEL" \
    --policy.device=cuda \
    --task="Pick up the blue block and lift it up." \
    --fps=15 \
    --duration=500 \
    --display_data="$DISPLAY_DATA"
