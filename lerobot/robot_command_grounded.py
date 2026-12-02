import os
import subprocess
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

ROBOT_SCRIPT = "/workspace/lerobot/lerobot_record_grounded.py"

MODEL_PATH = (
    "/workspace/lerobot/outputs/train/"
    "xvla_redblue_yolo_grounded_ft4k_20260928/"
    "checkpoints/004000/pretrained_model"
)

ROBOT_PORT = os.environ.get("ROBOT_PORT", "/dev/ttyACM0")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

FPS = 15
EPISODE_TIME = 60
RESET_TIME = 3


def classify_command(user_text: str) -> str:
    prompt = f"""
너는 로봇팔 명령 분류기다.

사용자 문장을 아래 중 정확히 하나로만 분류하라.

PICK_RED
PICK_BLUE
PICK_GREEN
PLACE
UNKNOWN

규칙:
- 빨간색 물체/블록을 집으라는 의미 -> PICK_RED
- 파란색 물체/블록을 집으라는 의미 -> PICK_BLUE
- 초록색 물체/블록을 집으라는 의미 -> PICK_GREEN
- 내려놔, 놓아줘, place 등의 의미 -> PLACE
- 그 외 -> UNKNOWN

위치 표현(왼쪽, 가운데, 오른쪽)은 분류에 사용하지 않는다.
출력은 반드시 위 라벨 하나만 출력한다.

사용자 명령:
{user_text}
"""

    response = client.responses.create(
        model="gpt-5.5",
        input=prompt,
    )

    return response.output_text.strip().upper()


def task_from_intent(intent: str):
    if intent == "PICK_RED":
        return "Pick up the red block and lift it up."

    if intent == "PICK_BLUE":
        return "Pick up the blue block and lift it up."

    if intent == "PICK_GREEN":
        return "Pick up the green block and lift it up."

    return None


def run_grounded_pick(intent: str):
    task = task_from_intent(intent)

    if task is None:
        print("지원하지 않는 pick 명령입니다.")
        return

    color = intent.replace("PICK_", "").lower()

    repo_id = f"happy/eval_grounded_{color}"
    root = f"/workspace/lerobot/evals/eval_grounded_{color}"

    # 기존 eval 폴더 삭제
    subprocess.run(
        ["rm", "-rf", root],
        check=False,
    )

    cmd = [
        "python3",
        ROBOT_SCRIPT,

        "--robot.type=omx_follower",
        f"--robot.port={ROBOT_PORT}",
        "--robot.id=omx_follower_arm",

        (
            "--robot.cameras="
            "{image: {type: opencv, "
            f"index_or_path: {CAMERA_INDEX}, "
            "width: 640, height: 480, fps: 15}}"
        ),

        "--display_data=false",
        "--play_sounds=false",

        f"--policy.path={MODEL_PATH}",
        "--policy.device=cuda",
        "--policy.empty_cameras=2",

        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={root}",
        f"--dataset.single_task={task}",

        "--dataset.num_episodes=1",
        f"--dataset.episode_time_s={EPISODE_TIME}",
        f"--dataset.reset_time_s={RESET_TIME}",
        f"--dataset.fps={FPS}",
        "--dataset.push_to_hub=false",
    ]

    print()
    print("================================")
    print("Intent :", intent)
    print("Task   :", task)
    print("Model  : Grounded X-VLA 4k")
    print("YOLO   : enabled")
    print("================================")
    print()

    confirm = input("로봇을 실행할까요? [y/N] ").strip().lower()

    if confirm != "y":
        print("취소했습니다.")
        return

    subprocess.run(cmd)


def main():
    print("Grounded X-VLA Robot Command")
    print("예: 빨간 블록 집어줘")
    print("예: 오른쪽에 있는 파란 거 집어")
    print("종료: exit")
    print()

    while True:
        user_text = input("명령 > ").strip()

        if not user_text:
            continue

        if user_text.lower() in {"exit", "quit", "종료"}:
            break

        try:
            intent = classify_command(user_text)
        except Exception as e:
            print("API 오류:", e)
            continue

        print("분류 결과:", intent)

        if intent in {"PICK_RED", "PICK_BLUE", "PICK_GREEN"}:
            run_grounded_pick(intent)

        elif intent == "PLACE":
            print("PLACE는 아직 grounded pick 경로와 분리되어 있습니다.")

        else:
            print("명령을 이해하지 못했습니다.")


if __name__ == "__main__":
    main()
PY
