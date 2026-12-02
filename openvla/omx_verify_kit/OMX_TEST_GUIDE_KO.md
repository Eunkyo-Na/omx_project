# OMX OpenVLA 학습 결과 검증 및 시험 환경 구성

이 문서는 프로젝트를 처음 보는 사람이 저장 확인부터 오프라인 평가,
카메라/grounding 입력 시험, 로봇 시험 준비까지 따라가는 실행 안내다.
정상 출력 예시는 형식을 보여주는 예시이며 실제 측정 결과가 아니다.

## 0. 무엇을 시험하는가

- 장비: NVIDIA Jetson AGX Orin 64GB급, OMX follower, RGB 카메라 1개.
- 모델: OpenVLA-7B 기반, OMX용 OpenVLA-OFT L1 action head + LoRA.
- 학습 데이터: red block 집어 올리기, 20 episode, 5,620 frame, 15FPS.
- 입력: YOLO/HSV로 red 주변만 원래 밝기를 유지한 전체 영상 + 현재 관절 위치 + 지시문.
- 출력: 8스텝 × 6채널의 위치 명령. 앞의 5개는 관절, 마지막은 그리퍼다.
- 관절 순서: shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
  wrist_flex.pos, wrist_roll.pos, gripper.pos.
- 학습 18 episode / 검증 마지막 2 episode. 정규화는 학습 데이터만으로 계산했다.
- 원시 위치 값의 단위가 도/라디안/정규화 위치 중 무엇인지는 로봇 구현에서 확인해야 한다.
- 본 학습 목표: 2,000 optimizer step. 500 step마다 저장한다.

중요한 구분:

1. 저장 성공: 필요한 파일이 존재하고 읽힌다.
2. 모델 복원 성공: base + LoRA + head + proprio projector + processor를 맞춰 로딩한다.
3. 오프라인 성능: 미사용 episode에서 시연 action을 얼마나 잘 예측하는가.
4. 실제 성능: 새 카메라 입력과 현재 자세에서 블록을 집어 올리는가.

1~3이 성공해도 4의 성공률을 대신하지 않는다. red만 학습했으므로 Blue/Green 선택이나
지시문 구분 성능도 이번 결과만으로 입증할 수 없다.

## 1. 터미널 종류

| 위치 | 프롬프트 예시 | 용도 |
|---|---|---|
| Windows PC PowerShell | PS C:\Users\...> | ZIP을 젯슨으로 전송 |
| 젯슨 호스트 | unicon@ubuntu:~$ | Docker 시작/장치 확인/결과 이미지 열기 |
| OpenVLA 컨테이너 | root@ubuntu:/workspace/...# | GPU 모델 검사/평가 |

아래 명령만 복사한다. 프롬프트와 출력 예시는 입력하지 않는다.
평가 스크립트는 로봇 제어 라이브러리를 불러오거나 관절 명령을 보내지 않는다.

## 2. 검증 패키지 옮기기

이 안내와 verify_omx.py, ground_snapshot.py가 들어 있는 omx_verify_kit.zip을 PC로 받는다.
젯슨 호스트에서 IP를 확인한다.

```bash
hostname -I
```

이전에 확인한 LAN IP는 192.168.0.138이다. 현재 값이 바뀌었다면 아래 IP를 수정한다.
Windows PowerShell에서:

```powershell
scp "$env:USERPROFILE\Downloads\omx_verify_kit.zip" unicon@192.168.0.138:/mnt/t500/robot_learning/openvla_work/
```

예상: 비밀번호 입력 후 전송률 100%. 비밀번호는 화면에 표시되지 않는다.
젯슨 호스트에서:

```bash
python3 -m zipfile -e /mnt/t500/robot_learning/openvla_work/omx_verify_kit.zip /mnt/t500/robot_learning/openvla_work
ls /mnt/t500/robot_learning/openvla_work/omx_verify_kit
```

예상: verify_omx.py, ground_snapshot.py, OMX_TEST_GUIDE_KO.md, physical_trials.csv.
이 패키지는 기존 학습 코드를 덮어쓰지 않는다.

## 3. 학습이 끝났는지 확인

젯슨 호스트에서:

```bash
docker ps -a --filter name=openvla-train
```

Up이면 컨테이너 실행 중, Exited면 정지 상태다. Up 자체가 학습 실행 중이라는 뜻은 아니다.
Up일 때만 다음을 실행한다.

```bash
docker top openvla-train -eo pid,etime,args
```

train_omx.py가 보이면 아직 학습 또는 마지막 저장/검증을 실행 중일 수 있다.
평가용 GPU 모델을 추가로 올리기 전 본 학습을 마치고 결과를 확인한다.
Exited면 저장 결과를 읽기 위해 시작한다. 학습을 자동 재시작하지는 않는다.

```bash
docker start openvla-train
docker exec -it openvla-train bash
```

이제 컨테이너 안이다.

```bash
cd /workspace/openvla_work/omx_verify_kit
export HF_HOME=/workspace/openvla_work/hf_cache
unset TRANSFORMERS_CACHE
python3 verify_omx.py status
```

목표 출력 형식:

```text
RUN: /workspace/openvla_work/runs/omx_lora_...
TARGET: 2000 | LAST_STEP: 2000
CHECKPOINT_FOLDERS: ['step-000500', 'step-001000', 'step-001500', 'step-002000']
VALIDATION: ... mean_normalized_l1 ...
STATUS LIST COMPLETE ...
```

| 결과 | 판단/다음 행동 |
|---|---|
| LAST_STEP=2000, final checkpoint, validation 모두 있음 | 4단계 저장 파일 검사 |
| 2000 미만 + 학습 프로세스 있음 | 진행 중, 기다림 |
| 2000 미만 + 학습 프로세스 없음 | 중간 종료. 기존 터미널/metrics 확인. 학습을 새로 시작하지 말고 결과 공유 |
| 2000인데 validation 없음 | 프로세스 확인. 마지막 저장/검증 중이거나 그 단계 오류일 수 있음 |

smoke_10은 실행 확인용 10스텝 테스트다. 본 학습과 혼동하지 않는다.

## 4. 저장 파일이 온전한지 확인

컨테이너에서:

```bash
python3 verify_omx.py inspect
```

기본값은 '설정이 2000스텝인 실행 중 가장 최근에 생성된 run'의 final checkpoint다.
최고 성능을 자동 선택하는 것이 아니다. 먼저 SELECTED_RUN이 의도한 run인지 확인한다.

정상 출력 형식:

```text
SELECTED_RUN: ...
SELECTED_CHECKPOINT: .../step-002000
ADAPTER_TENSORS: ... | LORA_TENSORS: ...
ACTION_NAMES: ['shoulder_pan.pos', ... , 'gripper.pos']
CHECKPOINT_FILES_OK ...
```

이 검사는 LoRA safetensors, head/projector, optimizer/RNG 저장 파일을 읽으며
NaN/Inf와 step 불일치를 검사한다. 검사 중 메모리를 일시적으로 사용한다.
Missing/empty ...라면 파일이 없거나 저장이 끝나지 않은 것이다. 무시하지 않는다.

다른 run을 직접 고르려면 실제 SELECTED_RUN 경로를 --run 뒤에 넣는다.
중간 체크포인트를 고르려면 --step 500 또는 1000/1500을 쓴다.

## 5. 검증 데이터로 실제 모델 평가

학습 때 작성된 validation.json은 처음 50개 샘플 등 제한된 연속 구간만 평가했을 수 있다.
이번 도구는 두 검증 episode 각각에서 고르게 20개씩, 총 최대 40개를 선택한다.
학습 episode에서도 각 2개씩 총 최대 36개를 평가해 학습/검증 격차를 본다.

컨테이너에서:

```bash
python3 -u verify_omx.py evaluate \
  --per-episode 20 \
  --train-per-episode 2 \
  --vision-probe \
  --out "/workspace/openvla_work/test_results/offline_$(date +%Y%m%d_%H%M%S)"
```

정상 출력 형식:

```text
SELECTED_CHECKPOINT: .../step-002000
Loading checkpoint shards: ... 3/3
RELOAD_OK | LoRA + 6D head + proprio projector + normalization
train ... | model L1=...
val ... | model L1=...
...
OFFLINE_EVAL_OK: /workspace/openvla_work/test_results/offline_...
```

RELOAD_OK는 단순 base 모델 로딩과 다르다. 학습한 LoRA, action head,
proprio projector를 정확한 저장 구조로 복원하고 shape를 검사한다.
결과는 report.json과 predictions.csv에 저장된다.

### 결과 읽는 법

| 지표 | 의미/판단 |
|---|---|
| normalized_l1.train.model | 학습 episode에서 정규화 action MAE |
| normalized_l1.val.model | 검증 episode에서 정규화 action MAE |
| hold_position | 현재 관절 위치를 그대로 유지하는 단순 예측 |
| train_mean | 학습 action 평균을 예측하는 단순 예측 |
| state_only_ridge | 이미지를 사용하지 않는 단순 state-only 회귀 |
| raw_unit_mae_per_joint | 관절별 원래 기록 단위의 MAE. 단위 확인 전 '몇 도'라고 해석하지 않음 |
| black_image_l1 | 같은 상태/지시문에서 이미지만 검게 바꾼 경우 |
| other_episode_image_l1 | 다른 검증 episode 이미지로 교체한 경우 |
| prediction_change_from_* | 이미지 변경이 출력에 미치는 변화량 |

평가 원칙:

- loss에 보편적인 합격 숫자는 없다. 관절 범위/실제 집기 허용 오차가 다르다.
- 학습 오차만 작고 검증 오차가 크면 과적합을 의심한다.
- model이 hold_position보다 못하면 '움직이지 않기'보다 다음 action 예측이 나쁜 것이다.
- state-only가 model과 비슷하거나 더 좋다면 영상 정보를 잘 쓰는지 추가 진단한다.
- black/swapped 이미지에서 오차가 커지는 것은 시각 의존의 단서다. 큰 변화만으로
  올바른 target 위치를 보고 있다는 증명은 아니다. 변화가 없더라도 두 이미지가
  매우 비슷하거나 action 영향이 작은 구간일 수 있다.
- 원래 task가 하나뿐이라 언어 선택 능력을 여기서 판정하지 않는다.
- best checkpoint를 이 검증 데이터로 골랐다면 같은 데이터의 점수는 선택에 사용된 점수다.
  새 실제 시험을 별도로 수행해야 한다.

### 필요할 때만 평가 확대

```bash
python3 -u verify_omx.py evaluate \
  --per-episode 100 \
  --train-per-episode 5 \
  --out "/workspace/openvla_work/test_results/offline_extended_$(date +%Y%m%d_%H%M%S)"
```

5단계에 에러/이상 결과가 있으면 다음으로 넘기지 말고 report.json과 오류를 확인한다.
학습을 다시 돌리기 전에 데이터/복원/정규화 중 어디 문제인지 구분한다.

## 6. 실제 카메라 시험 환경 구성

5단계를 마친 뒤 컨테이너에서 exit로 호스트로 돌아온다.

```bash
exit
```

카메라는 시연 수집 때와 같은 위치/각도/높이, 같은 작업대 기준으로 고정한다.
카메라가 뒤집히거나 좌우 반전되면 입력 분포가 달라진다.
우선 red block 하나만 두고 자동 노출/조명 변화와 팔이 target을 가리는 구간을 확인한다.

호스트에서 장치 확인:

```bash
ls -l /dev/v4l/by-id
```

보조 확인:

```bash
for p in /sys/class/video4linux/video*/name; do echo "$p"; cat "$p"; done
```

예시: USB camera의 캡처 노드가 video0일 수 있다. 실제 확인한 노드를 선택한다.
아래 /dev/video0은 예시다. 메타데이터용 노드 등 잘못된 노드면 프레임을 못 읽는다.

```bash
export CAMERA_DEVICE=/dev/video0
```

OpenVLA 컨테이너는 카메라 없이 생성됐으므로, 설치된 환경을 이미지로 저장하고
카메라만 연결한 별도 시험 컨테이너를 만든다. 원본 컨테이너를 삭제하지 않는다.

```bash
docker commit openvla-train openvla-eval-env:local
```

예상: sha256:... 이미지 ID 출력. 호스트에서 계속:

```bash
docker run -it \
  --name "openvla-eval-$(date +%Y%m%d_%H%M%S)" \
  --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e HF_HOME=/workspace/openvla_work/hf_cache \
  --device "$CAMERA_DEVICE":/dev/omx_camera \
  -v /mnt/t500/robot_learning/openvla_work:/workspace/openvla_work \
  -v /mnt/t500/robot_learning/lerobot_051/yolo_rgb/runs/rgb_detector_v2/weights:/weights:ro \
  -w /workspace/openvla_work/omx_verify_kit \
  openvla-eval-env:local bash
```

이 시험 컨테이너는 모터 USB 장치를 연결하지 않는다. 물리 동작 없이 카메라와 모델을 시험한다.

컨테이너에서:

```bash
unset TRANSFORMERS_CACHE
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

예상: CUDA: True / GPU: Orin.

```bash
python3 verify_omx.py camera --out /workspace/openvla_work/test_results/camera_check_01
```

예상:

```text
CAMERA_OK: (480, 640, 3) -> .../camera_rgb.png
```

이미 생성된 출력 경로는 덮어쓰지 않으므로 재실행은 camera_check_02 등으로 바꾼다.
640x480/15FPS 모드를 지원하지 않는 오류가 나오면 카메라 모드부터 확인한다.
그 상태에서 임의 해상도/색상 변환으로 학습 입력을 바꾸지 않는다.

이미지는 별도 젯슨 호스트 터미널에서 열 수 있다.

```bash
xdg-open /mnt/t500/robot_learning/openvla_work/test_results/camera_check_01/camera_rgb.png
```

예상: 실제 작업대와 red block이 보이고 색/좌우 방향이 맞는 이미지.

## 7. YOLO + HSV 입력 시험

시험 컨테이너에서 패키지를 먼저 확인한다.

```bash
python3 -c "import cv2, ultralytics; print('OpenCV:', cv2.__version__); print('Ultralytics:', ultralytics.__version__)"
```

ModuleNotFoundError가 나오면 멈추고, grounding 생성에 썼던 컨테이너의 해당 패키지
버전을 확인해 동일한 것을 설치한다. 환경을 확인하지 않고 torch까지 자동 업그레이드하지 않는다.

카메라 앞에 red block을 놓고 시험 컨테이너에서:

```bash
python3 -u ground_snapshot.py \
  --frames 60 \
  --out /workspace/openvla_work/test_results/grounding_check_01
```

예상 출력 형식:

```text
GROUNDING_CAPTURE_OK: {'YOLO': ..., 'HSV': ..., 'FALLBACK': ..., 'ORIGINAL': ...}
REVIEW: .../grounding_preview.jpg
MODEL_INPUT: .../grounded.png
```

설정은 제공받은 학습 전처리와 맞춘다: conf 0.10, HSV threshold/5x5 morphology/min area 250,
전체 bbox 크기 1.2배(양쪽 10%씩), background 0.10, 실패 시 직전 bbox 5프레임 유지,
그 후 원본. 각 새 capture 실행에서 bbox 이력을 초기화한다.
정확한 inference runtime도 같은 규칙을 적용해야 한다.

별도 호스트 터미널:

```bash
xdg-open /mnt/t500/robot_learning/openvla_work/test_results/grounding_check_01/grounding_preview.jpg
```

왼쪽은 bbox를 그린 검토용 원본, 오른쪽은 실제 모델 입력이다. 오른쪽에는 사각형을 그리지 않는다.

확인할 것:

- red가 보일 때 실제 red block을 강조하는가.
- 빨간 로봇 부품/배경을 HSV가 잘못 선택하지 않는가.
- 블록이 가려지거나 화면 밖으로 나갔을 때 이전 bbox가 무한 유지되지 않는가.
- 배경을 어둡게 해도 팔과 target의 상대 위치가 학습 입력과 같은 형태인가.

Grounded rate 100% 자체는 합격 기준이 아니다. 오검출이 많은 100%보다 올바른 처리가 중요하다.
이 capture는 전처리 경로 검사다. 처리 지연/실시간 camera queue 검증은 제어 client 연결 시 별도 수행한다.

## 8. 실제 카메라 이미지에서 추론 출력만 시험

시험 컨테이너에서:

```bash
python3 -u verify_omx.py snapshot \
  --image /workspace/openvla_work/test_results/grounding_check_01/grounded.png \
  --reference-frame 0 \
  --out /workspace/openvla_work/test_results/snapshot_check_01
```

예상:

```text
RELOAD_OK ...
"state_source": "RECORDED frame 0; not current robot state"
"predicted_position_chunk": ...
"predicted_first_step_delta": ...
SNAPSHOT_DRYRUN_OK | action_shape=(8,6) | ROBOT_COMMANDS_SENT=0
```

이 단계는 '현재 카메라 + 기록된 예시 관절 상태'를 넣어 입력/모델/출력 경로만 확인한다.
현재 로봇 자세를 읽은 것이 아니므로 이 결과를 로봇에 보내면 안 된다.
normalized prediction을 원래 기록 단위로 역변환하며 finite/shape를 검사한다.
outside_training_bounds=False여도 기계적 관절 범위와 충돌 안전을 보장하지 않는다.

현재 실제 관절값이 확보되면 다음 형식의 JSON 파일을 사용한다.
수치는 실제 측정값이며 예시 숫자를 임의로 넣지 않는다.

```json
{
  "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
  "positions": ["실측값1", "실측값2", "실측값3", "실측값4", "실측값5", "실측값6"]
}
```

실제 파일에서는 positions를 문자열이 아닌 숫자 6개로 바꾼다.
정확한 측정/단위가 확인된 후에는 --reference-frame 0 대신
--state-file /workspace/openvla_work/current_state.json을 사용한다.

## 9. 실제 OMX 제어 연결 전에 필요한 구성 확인

현재 대화에서 확인된 것은 데이터 채널 순서뿐이다. 로봇 USB 포트, calibration ID,
기록된 position의 단위/정규화, 명령 함수는 아직 확인되지 않았다.
따라서 여기서 임의의 포트나 관절각을 넣어 움직이는 명령을 만들지 않는다.
아래는 모두 구성 확인용이며 모터를 움직이지 않는다.

젯슨 호스트에서:

```bash
ls -l /dev/serial/by-id
```

```bash
docker ps -a
```

```bash
docker inspect lerobot-data60 --format '{{json .HostConfig.Devices}}'
```

```bash
find /mnt/t500/robot_learning/lerobot_051 -maxdepth 5 -type f \( -name '*robot_command*' -o -name '*rollout*.py' -o -name '*omx*config*' \)
```

시연 수집/기존 X-VLA 실행에 실제 사용했던 명령과 위에서 찾은 제어 스크립트를 함께 확인한다.
파일 이름만으로 가장 그럴듯한 calibration을 선택하지 않는다.
목표는 다음 항목을 명확히 하는 것이다.

| 항목 | 확인할 실제 값 |
|---|---|
| 로봇 포트 | /dev/serial/by-id/... 실제 연결 |
| 로봇 ID / calibration | 수집 때 사용했던 동일한 값 |
| get_observation 결과 | 데이터의 6채널 이름/순서/단위와 일치 |
| send_action 의미 | 절대 위치인지, delta인지, 드라이버 정규화 여부 |
| 현재 관절값 획득 | 새 observation이며 이미지와 시간 차이가 허용되는지 |
| joint limits / 한 번의 이동량 | 실제 드라이버/기구의 값. 학습 min/max로 대체하지 않음 |
| 제어 주기 | 데이터는 15FPS. action 8개는 약 0.53초 분량 |

이 출력을 보내면 실제 사용 중인 LeRobot/OMX API에 맞춘 bridge 명령을 확정할 수 있다.
이 패키지는 bridge가 없는 상태에서도 3~8단계를 독립 실행할 수 있다.

## 10. 제어 bridge가 연결된 뒤의 실제 시험 절차

이 절차는 해야 할 시험과 판정 기준이다. bridge 실행 명령은 9단계에서 확인한
실제 API/단위를 사용해야 하며, 아직 존재하지 않는 실행 파일 이름을 명령처럼 제시하지 않는다.

### A. 관절값 읽기와 dry-run

1. 제어 프로그램 하나만 OMX 포트를 사용한다.
2. 현재 관절 6채널을 읽어 이름/범위를 수집 데이터와 대조한다.
3. 현재 이미지에 YOLO/HSV 전처리를 하고 실제 현재 state와 함께 모델에 넣는다.
4. 8×6 출력을 원래 단위로 역변환한다.
5. 명령 전송을 끈 상태로 원시 state, action, action-state, 시간과 bbox source를 기록한다.

기대: 현재 state와 출력이 같은 단위/순서이며, 같은 장면에서 출력이 유한하고 재현 가능하다.
강한 좌향 편향이 의심되면 같은 시작 자세에서 red의 좌/중/우 위치만 바꿔 출력 변화를 기록한다.
관절 변화 방향만으로 Cartesian 이동 방향을 단정하지 말고 기구학/실제 소규모 동작으로 확인한다.

### B. 작은 단일 동작

1. 물체 없는 작업 공간에서 검증한 joint limit와 이동량 제한을 켠다.
2. 첫 action만 적용하고 정지한다. 처음부터 chunk 8개를 한 번에 실행하지 않는다.
3. measured state가 의도한 방향으로 변하는지 확인한다.
4. 문제 없으면 관측→추론→제한된 action→재관측으로 연결한다.

기대: 그리퍼 채널이 팔 관절로 들어가지 않고, 관절 순서/단위가 맞으며,
예측이 범위를 벗어나거나 관측이 오래되면 명령을 전송하지 않는다.
raw prediction이 유한하다는 것만으로 이 단계에 합격하지 않는다.

### C. red 집기 시험

- 카메라 영상 기준 좌/중/우 표시를 작업대에 정한다.
- 모두 시연 때 사용한 도달 가능한 작업 영역 안에서 배치한다.
- 같은 검증된 시작 자세, 같은 블록, 같은 조명/카메라를 사용한다.
- 각 위치 5회, 총 15회. physical_trials.csv에 정해진 순서로 기록한다.
- 접근 성공/파지 성공/들기 성공을 분리해서 기록한다.
- '블록이 작업대에서 완전히 떨어지고 3초 유지'를 lift 성공의 제안 기준으로 사용한다.
- 실패 시 잘못된 위치 접근, 위치 오차, 미끄러짐, 가림, 시간 초과, 제어 오류로 구분한다.

시험 전에 정할 제안 기준: 전체 12/15 이상(80%)을 1차 시연 목표로 삼되,
위치별 결과도 따로 보고한다. 15회만으로 광범위한 일반화/안전성을 입증하지는 않는다.
한 위치의 반복 실패를 전체 평균으로 숨기지 않는다.

기대하는 결과 기록 형식:

```text
Left:  성공 횟수/5
Center: 성공 횟수/5
Right: 성공 횟수/5
전체: 성공 횟수/15
실패 유형: ...
```

실제 숫자는 시험 후 채운다. offline loss를 이 성공률로 바꿔 쓰지 않는다.

## 11. 중단/오류별 대응

| 메시지 | 원인/행동 |
|---|---|
| container ... is not running | 호스트에서 docker start 후 exec |
| --out: command not found | 옵션만 실행했음. 전체 python 명령을 복사 |
| FileExistsError ... --out | 기존 결과 보호. 새 출력 경로 사용 |
| Missing/empty checkpoint component | 저장 불완전/잘못된 run 선택. 자동으로 새 학습하지 않음 |
| CUDA unavailable | GPU runtime 연결 확인. torch 재설치부터 하지 않음 |
| Wrong cache for this run | 학습 때와 다른 cache 선택. 기록된 manifest와 일치시킴 |
| size mismatch / missing keys | 잘못된 base/adapter/head/runtime 조합 |
| 카메라 busy | 다른 카메라 소비 프로세스 종료 후 재시험 |
| 카메라 모드 unsupported | 캡처 노드/640x480 15FPS 지원 확인 |
| ModuleNotFoundError ultralytics | 기존 grounding 환경의 버전을 확인 후 동일 환경 구성 |
| NaN/Inf | 다음 단계로 진행하지 않고 입력/저장파일/수치 경로 확인 |

## 12. 결과 공유 목록

1. status와 inspect 출력
2. offline 평가 폴더의 report.json
3. 카메라/grounding 검토 이미지
4. snapshot dry-run 출력 (실측 state인지 recorded state인지 함께 표기)
5. 9단계 로봇 설정 확인 출력 및 기존 제어 스크립트
6. bridge 연결 후 physical_trials.csv

도구 검사 범위: 문법, status 파싱, 부분 저장 거부, 역정규화 수학을 로컬에서 검사했다.
실제 checkpoint 재로딩/GPU 평가/카메라 캡처는 사용자 장비에서 실행 검증해야 한다.
로봇 제어 bridge는 실제 포트/단위/API 확인 후 별도 구현해야 한다.
