# OMX VLA Project

Jetson에서 OpenMANIPULATOR-X로 블록을 집는 VLA 학습·추론 프로젝트입니다.

| 폴더 | 내용 |
| --- | --- |
| `lerobot/` | 데이터 기록, YOLO·HSV 전처리, SmolVLA·X-VLA 학습 실행 스크립트, OpenAI API 명령 처리, Jetson Docker 설정 |
| `openvla/` | OpenVLA-OFT 데이터 준비·학습, 추론 서버, 로봇 클라이언트와 테스트 도구 |
| `yolo/` | VLA 입력 전처리에 사용한 `rgb_detector_v2`의 데이터셋과 학습 설정 |

## YOLO·HSV 입력 전처리

LeRobot의 학습 데이터 전처리와 VLA 실행 코드, OpenVLA의 라이브 추론 및 검증 코드에서 `rgb_detector_v2`를 사용합니다. 학습 설정은 `yolo/runs/rgb_detector_v2/args.yaml`에 있고, 빨강·파랑·초록 클래스는 `yolo/dataset/data.yaml`에 정의돼 있습니다.

기존 Jetson 환경에서 전처리 코드는 `/workspace/lerobot/yolo_rgb/runs/rgb_detector_v2/weights/best.pt`에 있는 학습 가중치를 읽습니다. OpenVLA 라이브 클라이언트와 카메라 검증 도구는 `--weights`로 경로를 지정할 수 있습니다.

## 실행 환경

LeRobot 스크립트는 [LeRobot 커밋 `1396b9fa`](https://github.com/huggingface/lerobot/commit/1396b9fab7aecddd10006c33c47a487ffdcb54b4) 기반 환경에서 실행했습니다. OpenVLA-OFT 구성과 실행 절차는 각 키트의 문서와 라이선스를 참고하세요. 스크립트에 나오는 Jetson의 장치 경로, 컨테이너 경로와 체크포인트 경로는 사용하는 환경에 맞게 설정해야 합니다.

OpenAI API를 호출하는 `lerobot/robot_command.py`와 `lerobot/robot_command_grounded.py`는 실행 환경의 `OPENAI_API_KEY`를 읽습니다. `.env.example`에 변수 이름과 예시 설정이 있습니다. OpenVLA 라이브 추론 서버는 실행 시 클라이언트용 토큰 파일을 만듭니다.

수집 데이터와 평가 자료는 접근 권한이 있는 계정으로 [Hugging Face 데이터셋](https://huggingface.co/datasets/Eun0401/omx-project-data)에서 확인할 수 있습니다.
