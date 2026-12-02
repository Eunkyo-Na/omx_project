# OMX OpenVLA 실제 집기 실행

이 키트는 기존 1000-step 모델을 사용한다. 추가 학습이나 Docker commit은 없다.
실제 집기 성공 여부는 아직 검증되지 않았다. 학습/오프라인 검증 통과가 집기 성공을 보장하지 않는다.

## 확인된 환경

- Jetson AGX Orin, openvla-train 컨테이너의 GPU PyTorch 환경
- lerobot-data60 컨테이너: /dev/ttyACM0, /dev/video0 확인됨
- 수집 단위: use_degrees=False. 팔 5개는 -100~100 정규화, 그리퍼 0~100
- 명령 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
- 체크포인트: /workspace/openvla_work/runs/omx_lora_20261025_173340/step-001000
- 원래 follower calibration ID: omx_follower_arm. 파일이 없거나 확인된 공장 설정과 다르면 중단한다.

## 1. Windows CMD에서 전송

ZIP을 다운로드한 뒤 Windows 명령 프롬프트(CMD)에서 실행한다.

```bat
scp "%USERPROFILE%\Downloads\omx_live_kit.zip" unicon@192.168.0.138:/mnt/t500/robot_learning/openvla_work/
```

## 2. Jetson 호스트에서 압축 풀기

```bash
python3 -m zipfile -e /mnt/t500/robot_learning/openvla_work/omx_live_kit.zip /mnt/t500/robot_learning/openvla_work
```

## 3. 터미널 A: 모델 서버

Jetson 호스트에서 실행한다. 이 터미널은 유지한다.

```bash
docker start openvla-train
docker exec -it openvla-train bash -lc 'export HF_HOME=/workspace/openvla_work/hf_cache; unset TRANSFORMERS_CACHE; cd /workspace/openvla_work/omx_live_kit && python3 -u policy_server.py --run /workspace/openvla_work/runs/omx_lora_20261025_173340 --step 1000'
```

예상: 체크포인트 로드, RELOAD_OK, Warming up inference, POLICY_READY port=8765 | step=1000 | action=(8,6).
POLICY_READY가 나온 뒤 다음 단계로 간다. 모델을 올리고 워밍업하는 동안 시간이 걸릴 수 있다.
서버는 기존 openvla-train의 host 네트워크를 전제로 한다. 액세스 토큰이 자동 생성되며 토큰 없이 요청할 수 없다.

## 4. 터미널 B: 로봇 실행 준비

다른 Jetson 호스트 터미널에서 실행한다.
동일한 ttyACM0를 쓰는 텔레옵/ROS/다른 로봇 제어 프로그램은 종료해 둔다.
카메라는 수집 당시 시점으로 놓고 빨간 블록을 학습 시 사용한 작업 공간에 보이게 둔다.
팔은 시연 시작 자세에 놓고 그리퍼는 비워 둔다. 실행 중 사람이 팔이나 물체를 잡지 않는다.
갑작스러운 움직임에는 물리적인 모터 전원 차단을 사용한다.

```bash
docker start lerobot-data60
docker cp /mnt/t500/robot_learning/openvla_work/omx_live_kit lerobot-data60:/tmp/
docker exec lerobot-data60 python3 -c "import cv2, av, ultralytics; print('ROBOT_DEPENDENCIES_OK')"
```

ultralytics만 없다고 나오면 설치한다. PyTorch는 재설치하지 않는다.

```bash
docker exec lerobot-data60 python3 -m pip install --no-deps ultralytics ultralytics-thop
```

## 5. 실제 움직임: 20초 실행

터미널 B의 Jetson 호스트에서 실행한다. 이 명령은 실제 모터에 목표 위치를 보낸다.

```bash
docker exec -it lerobot-data60 python3 -u /tmp/omx_live_kit/live_robot.py --execute --seconds 20 --out /workspace/lerobot/omx_live_results/trial_$(date +%Y%m%d_%H%M%S)
```

예상 출력:

```text
RED_READY YOLO (...)
CURRENT_STATE: {...}
ROBOT_EXECUTION_STARTED | normalized positions | Ctrl+C: hold and exit
cycle=1 grounding=YOLO inference=...s commands=4
...
TRIAL_FINISHED | commands=... | results=...
HOLD_POSITION_SENT | torque remains enabled; support arm before removing motor power
```

YOLO 대신 HSV가 나오는 것도 정상이다. 현재 빨간 영역을 처음에 확인하지 못하면 모터 연결 전에 중단한다.
실행 중 YOLO 실패→HSV→직전 bbox 최대 5개 처리 프레임→원본 유지 순서로 동작한다.
카메라 입력과 grounding은 별도 스레드에서 갱신하며 검출이 느리면 처리 속도가 15fps에 미달할 수 있다.
모델은 현재 영상/관절 상태로 8개 목표를 예측하고, 첫 4개를 최대 15Hz로 실행한 뒤 다시 추론한다.
추론 대기 중에는 마지막 목표를 유지한다. 추론을 포함한 전체 실행은 연속 15Hz가 아니다.

팔 목표 변화는 명령당 최대 0.5 정규화 단위, 그리퍼도 드라이버의 공통 제한으로 최대 0.5다.
이 제한은 충돌 검출이나 기계적 안전 한계가 아니다. 최초 시험 속도를 낮추기 위한 제한이다.
학습 action 범위로 예측을 제한하고 NaN/잘못된 상태/오래된 영상/응답을 차단한다.
너무 느리거나 제한 때문에 목표에 도달하지 못할 수 있으므로 실패가 곧 모델 성능만의 문제는 아니다.

Ctrl+C는 현재 측정 위치로 hold 명령을 시도하고 종료한다. 종료 시 토크를 유지한다.
팔을 지지한 뒤 모터 전원을 끈다. HOLD_FAILED라면 소프트웨어 정지가 보장되지 않는다.
연결 과정의 드라이버 configure()는 토크/운전 모드/PID를 설정한다. dry-run도 완전한 무변경 읽기는 아니다.

## 6. 결과 판단

commands가 증가하면 모델→드라이버 명령 연결이 동작한 것이다. 집기 성공 여부는 직접 관찰한다.
기록: 호스트 /mnt/t500/robot_learning/lerobot_051/omx_live_results/trial_날짜시간/
initial_raw.png, initial_grounded.png, policy.json, trial.jsonl을 남긴다.
trial.jsonl에는 입력 상태, 전체 8개 예측, 지연, 실제 전달된 목표가 기록된다.

빨간 블록 쪽으로 접근했는지, 그리퍼가 닫혔는지, 바닥에서 들어 올려 유지했는지 구분해 기록한다.
처음 시험은 20초 동안만 진행한다. 서버 터미널 A는 별도로 Ctrl+C로 종료한다.

## 검증 범위

이 배포본은 Python 문법 검사 및 목표 변화 제한/비정상 상태 차단 검사를 통과했다.
실제 Jetson 모델 재로드, 현재 컨테이너 네트워크, 카메라 동시 처리 및 하드웨어 동작은 이 배포본으로 아직 검증하지 않았다.
HTTP 연결 오류라면 host 네트워크와 Docker bridge 주소 172.17.0.1을 확인한다.
인증 오류는 터미널 A 서버 재시작으로 토큰이 바뀐 경우다. 단계 4의 docker cp를 다시 실행한다.
