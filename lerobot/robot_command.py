import os
import json
import uuid
import subprocess
from datetime import datetime
from pathlib import Path

from openai import OpenAI


# ============================================================
# 사용자 설정
# ============================================================

# 오늘 실제 follower 포트를 확인해서 맞출 것
ROBOT_PORT = os.getenv("ROBOT_PORT", "/dev/ttyACM0")

# USB 카메라
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

# OpenAI 모델
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")

# 처음 테스트할 때는 True 권장.
# 잘 되는 것 확인한 뒤 False로 바꾸면
# 자연어 입력 후 바로 로봇이 실행됨.
REQUIRE_CONFIRMATION = True

# 한 번 행동할 최대 시간
EPISODE_TIME = 60

# 카메라 FPS
FPS = 15


# ============================================================
# 학습된 SmolVLA 모델
# ============================================================

PICK_MODEL = (
    "/workspace/lerobot/outputs/train/"
    "smolvla_rgb_blocks_20260803/"
    "checkpoints/020000/pretrained_model"
)

PLACE_MODEL = (
    "/workspace/lerobot/outputs/train/"
    "smolvla_place_front_20260804/"
    "checkpoints/020000/pretrained_model"
)


# ============================================================
# 허용되는 행동
# ============================================================

COMMANDS = {
    "PICK_GREEN": {
        "model": PICK_MODEL,
        "task": "Pick up the green block and lift it up.",
        "description": "초록색 블록 집기",
    },

    "PICK_RED": {
        "model": PICK_MODEL,
        "task": "Pick up the red block and lift it up.",
        "description": "빨간색 블록 집기",
    },

    "PICK_BLUE": {
        "model": PICK_MODEL,
        "task": "Pick up the blue block and lift it up.",
        "description": "파란색 블록 집기",
    },

    "PLACE": {
        "model": PLACE_MODEL,
        "task": "Place the block you are holding in front of you.",
        "description": "들고 있는 블록을 앞에 놓기",
    },
}

ALLOWED_INTENTS = set(COMMANDS.keys()) | {"UNKNOWN"}


# ============================================================
# OpenAI
# ============================================================

client = OpenAI()


def understand_command(user_text: str) -> dict:
    """
    자연어를 아래 5개 intent 중 하나로 변환한다.

    PICK_GREEN
    PICK_RED
    PICK_BLUE
    PLACE
    UNKNOWN
    """

    instructions = """
You are the command interpreter for a robotic arm.

You MUST classify the user's command into exactly one of:

PICK_GREEN
PICK_RED
PICK_BLUE
PLACE
UNKNOWN

Definitions:

PICK_GREEN:
The user wants the robot to pick up or lift the green block.

PICK_RED:
The user wants the robot to pick up or lift the red block.

PICK_BLUE:
The user wants the robot to pick up or lift the blue block.

PLACE:
The user wants the robot to place, put down, release,
or set down the object that it is already holding in front of it.

UNKNOWN:
Anything else, or any ambiguous command that cannot be mapped safely.

The user may speak Korean, English, or mixed Korean/English.

Examples:

"초록색 들어줘" -> PICK_GREEN
"초록 블록 집어" -> PICK_GREEN
"green block 잡아줘" -> PICK_GREEN

"빨간 거 집어줘" -> PICK_RED
"레드 블록 들어" -> PICK_RED

"파란색 블록 들어 올려" -> PICK_BLUE
"blue 집어줘" -> PICK_BLUE

"그거 앞에 놔" -> PLACE
"들고 있는 거 내려놔" -> PLACE
"앞에 놓아줘" -> PLACE
"put it down in front" -> PLACE

If the user says only something like:
"블록 집어줘"
without specifying a color, return UNKNOWN.

Never invent a new robot action.
"""

    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=instructions,
        input=user_text,
        text={
            "format": {
                "type": "json_schema",
                "name": "robot_command",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "intent": {
                            "type": "string",
                            "enum": [
                                "PICK_GREEN",
                                "PICK_RED",
                                "PICK_BLUE",
                                "PLACE",
                                "UNKNOWN",
                            ],
                        }
                    },
                    "required": ["intent"],
                    "additionalProperties": False,
                },
            }
        },
    )

    result = json.loads(response.output_text)

    intent = result.get("intent", "UNKNOWN")

    # API 결과를 한 번 더 로컬 whitelist로 검사
    if intent not in ALLOWED_INTENTS:
        intent = "UNKNOWN"

    return {
        "intent": intent
    }


# ============================================================
# 기본 환경 검사
# ============================================================

def preflight_check(model_path: str) -> bool:

    model_file = Path(model_path) / "model.safetensors"

    if not model_file.exists():
        print()
        print("[ERROR] 모델 파일을 찾을 수 없습니다.")
        print(model_file)
        return False

    if not Path(ROBOT_PORT).exists():
        print()
        print(f"[ERROR] 로봇 포트가 없습니다: {ROBOT_PORT}")
        print("호스트에서 다음 명령으로 포트를 확인하세요:")
        print("  ls -l /dev/ttyACM*")
        return False

    return True


# ============================================================
# SmolVLA 실행
# ============================================================

def run_robot(intent: str):

    if intent not in COMMANDS:
        print("실행할 수 없는 명령입니다.")
        return

    command_info = COMMANDS[intent]

    model = command_info["model"]
    task = command_info["task"]

    if not preflight_check(model):
        return

    # 평가 데이터가 매번 겹치지 않도록 고유 이름 생성
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]

    run_name = f"eval_{intent.lower()}_{timestamp}_{short_id}"

    eval_root = (
        f"/workspace/lerobot/evals/natural_language/{run_name}"
    )

    repo_id = f"happy/{run_name}"

    Path("/workspace/lerobot/evals/natural_language").mkdir(
        parents=True,
        exist_ok=True,
    )

    camera_config = (
        "{camera1: {"
        "type: opencv, "
        f"index_or_path: {CAMERA_INDEX}, "
        "width: 640, "
        "height: 480, "
        f"fps: {FPS}"
        "}}"
    )

    cmd = [
        "/opt/venv/bin/lerobot-record",

        "--robot.type=omx_follower",
        f"--robot.port={ROBOT_PORT}",
        "--robot.id=omx_follower_arm",

        f"--robot.cameras={camera_config}",

        "--display_data=false",
        "--play_sounds=false",

        f"--policy.path={model}",
        "--policy.device=cuda",
        "--policy.empty_cameras=2",

        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={eval_root}",
        f"--dataset.single_task={task}",

        "--dataset.num_episodes=1",
        f"--dataset.episode_time_s={EPISODE_TIME}",
        "--dataset.reset_time_s=5",
        f"--dataset.fps={FPS}",
        "--dataset.push_to_hub=false",
    ]

    print()
    print("=" * 60)
    print("로봇 실행")
    print("=" * 60)
    print(f"행동 : {intent}")
    print(f"설명 : {command_info['description']}")
    print(f"Task : {task}")
    print(f"Model: {model}")
    print("=" * 60)
    print()

    # PLACE는 학습 조건상 이미 물체를 잡고 있어야 함
    if intent == "PLACE":
        print("[주의] PLACE 모델은 로봇이 이미 블록을")
        print("       잡고 있는 상태에서 시작해야 합니다.")
        print()

    if REQUIRE_CONFIRMATION:
        answer = input("실행할까요? [y/N] > ").strip().lower()

        if answer not in ("y", "yes", "ㅇ", "예"):
            print("취소했습니다.")
            return

    print()
    print("로봇 동작 시작")
    print("긴급 정지: Ctrl+C")
    print()

    try:
        result = subprocess.run(cmd)

        print()

        if result.returncode == 0:
            print("동작 실행 완료.")
        else:
            print(
                f"LeRobot이 오류 코드 "
                f"{result.returncode}로 종료되었습니다."
            )

    except KeyboardInterrupt:
        print()
        print("사용자가 동작을 중지했습니다.")

    except FileNotFoundError:
        print()
        print("[ERROR] lerobot-record 명령을 찾을 수 없습니다.")
        print("LeRobot 컨테이너 내부에서 실행하고 있는지 확인하세요.")

    except Exception as e:
        print()
        print(f"[ERROR] 로봇 실행 중 오류: {e}")


# ============================================================
# 메인 루프
# ============================================================

def main():

    if not os.getenv("OPENAI_API_KEY"):
        print("=" * 60)
        print("OPENAI_API_KEY가 설정되어 있지 않습니다.")
        print()
        print('export OPENAI_API_KEY="YOUR_API_KEY"')
        print("=" * 60)
        return

    print()
    print("=" * 60)
    print("   Natural Language SmolVLA Robot Controller")
    print("=" * 60)

    print()
    print("가능한 행동:")
    print("  - 초록 블록 집기")
    print("  - 빨간 블록 집기")
    print("  - 파란 블록 집기")
    print("  - 들고 있는 블록 앞에 놓기")

    print()
    print("종료하려면 '종료' 또는 'quit' 입력")
    print()

    while True:

        try:
            user_text = input("명령 > ").strip()

        except (KeyboardInterrupt, EOFError):
            print()
            print("프로그램 종료")
            break

        if not user_text:
            continue

        if user_text.lower() in {
            "quit",
            "exit",
            "q",
            "종료",
            "끝",
        }:
            print("프로그램 종료")
            break

        print()
        print("명령을 해석하는 중...")

        try:
            result = understand_command(user_text)

        except Exception as e:
            print()
            print(f"[API ERROR] {e}")
            print("로봇은 실행하지 않습니다.")
            print()
            continue

        intent = result["intent"]

        print(f"해석 결과: {intent}")

        if intent == "UNKNOWN":
            print()
            print("명령을 안전하게 해석할 수 없습니다.")
            print("로봇은 움직이지 않습니다.")
            print()
            continue

        run_robot(intent)

        print()


if __name__ == "__main__":
    main()
