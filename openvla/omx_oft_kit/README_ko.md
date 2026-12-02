# OMX / OpenVLA-OFT LoRA 실행 안내

현재 준비된 Jetson OpenVLA 컨테이너용이다. 기존 OpenVLA-OFT 저장소,
LeRobot 컨테이너 및 원본 데이터는 수정하지 않는다.

## 상태와 한계

- Python 3.12, torch 2.7.0, CUDA 12.8, Transformers OFT fork 4.40.1,
  tokenizers 0.19.1, timm 0.9.10, peft 0.11.1 환경을 전제로 한다.
- GPU 모델 로딩은 사용자 장비에서 이미 확인됐다. 이 패키지의 GPU 학습은
  아직 실행 검증하지 않았다. 먼저 10 optimizer step으로 검증한다.
- 함께 들어 있는 upstream runtime은 OpenVLA-OFT commit
  e4287e94541f459edc4feabc4e181f537cd569a8에서 필요한 모듈만 가져왔다.
  import 경로만 분리하고 OMX용 constants를 제공한다. MIT 라이선스 참조.
- 공식 RLDS launcher를 수정한 것이 아니라 OFT 모델/L1 head를 재사용하는
  단일 GPU 전용 PyTorch 학습기다. TensorFlow/RLDS는 사용하지 않는다.
- 모델 내부의 6차원/8스텝 action slots와 L1 head를 일치시킨다.
  LoRA는 vision 및 language의 linear 층에 적용한다. proprio 입력은 기본 유지한다.
- ground truth action을 입력으로 주지 않는다. L1 회귀용 action token slot은
  고정 placeholder이며 OFT forward에서 해당 embedding을 0으로 만든다.
- 원래 기록된 위치 단위를 보존한다. 라디안/도 단위 변환은 하지 않는다.
- 기본 18개 학습/마지막 2개 검증 에피소드. 학습 에피소드만 사용해 정규화한다.
  각 에피소드 마지막 7개 시작점은 제외하여 8프레임 target을 보장한다.
- task가 red 하나뿐이므로 색상 선택 일반화를 입증하는 데이터는 아니다.
- grounding 비율은 검출 정확도가 아니다. 에피소드 경계 bbox 초기화 수정본으로
  재생성하고 grounding_review.jpg 및 원본/처리 영상으로 대상 강조를 확인한다.
- checkpoint에는 adapter, L1 head, proprio projector, processor, 정규화/관절순서,
  runtime, optimizer/RNG가 저장된다. 이 버전은 자동 resume CLI를 제공하지 않는다.
  로봇 추론에는 이 구성요소와 같은 입력 처리를 다시 로딩하는 별도 client가 필요하다.

## 1. 파일 위치

ZIP을 젯슨 호스트의 다음 위치에 두고 압축을 푼다.

    /mnt/t500/robot_learning/openvla_work/omx_oft_kit.zip

호스트에서 실행:

```bash
python3 -m zipfile -e /mnt/t500/robot_learning/openvla_work/omx_oft_kit.zip /mnt/t500/robot_learning/openvla_work
docker exec -it openvla-train bash
```

이하 명령은 모두 컨테이너 안에서 실행한다.

```bash
cd /workspace/openvla_work/omx_oft_kit
export HF_HOME=/workspace/openvla_work/hf_cache
unset TRANSFORMERS_CACHE
python3 -m pip install --no-deps "diffusers==0.30.3"
```

Diffusers는 upstream action_heads.py의 import 의존성이다. 실제 학습은 L1이며
diffusion을 사용하지 않는다. torch/torchvision을 다시 설치하지 않는다.

## 2. 데이터 준비

```bash
python3 prepare_data.py \
  --root /datasets/omx_red_20ep_yolo_hsv_grounded \
  --out /workspace/openvla_work/omx_red_grounded_cache
```

영상을 한 번만 순서대로 디코딩해 무손실 RGB .npy cache를 만든다.
5,620장, 640×480 RGB이면 약 4.82GiB다. 매 샘플마다 AV1 탐색을 하지 않는다.
영상 PTS와 데이터 timestamp/episode 길이가 맞지 않으면 중단한다.
출력 폴더가 이미 존재하면 덮어쓰지 않고 중단한다. 재실행 시 다른 --out을 쓴다.
manifest.json은 전체 검증을 마친 후에만 생성한다.

출력: images.npy, signals.npz, manifest.json, grounding_review.jpg.
grounding_review.jpg에는 모든 에피소드의 시작/중간/마지막 프레임이 있다.
정적인 접촉/가림 프레임까지 완전히 검증하는 것은 아니므로 이상 구간은 영상을 본다.

```bash
python3 train_omx.py --cache /workspace/openvla_work/omx_red_grounded_cache --check-data
```

## 3. 10스텝 학습 확인

```bash
python3 -u train_omx.py \
  --cache /workspace/openvla_work/omx_red_grounded_cache \
  --out /workspace/openvla_work/runs/omx_smoke_10 \
  --steps 10 --accum 1 --rank 16 --lr 1e-4
```

첫 스텝에 LoRA/head/proprio의 유한하고 0이 아닌 gradient를 확인한다.
각 optimizer step마다 loss, 초/step, peak_allocated_GiB를 출력한다.
초/step은 배치 1 기준이며 accum을 바꾸면 시간도 바뀐다.
첫 스텝은 초기화 비용으로 느릴 수 있으므로 이후 값을 기준으로 추정한다.
학습 검증을 통과해도 실제 파지 성공은 별도 로봇 평가가 필요하다.

## 4. 본 학습: 10스텝 결과 및 영상 확인 후 실행

아래 2,000스텝은 첫 실험용 설정이지 충분한 성공률을 보장하는 수치가 아니다.
accum=4로 유효 배치 4를 사용한다. 새로운 run으로 초기 모델부터 시작한다.

```bash
python3 -u train_omx.py \
  --cache /workspace/openvla_work/omx_red_grounded_cache \
  --out /workspace/openvla_work/runs/omx_lora_2000 \
  --steps 2000 --accum 4 --rank 16 --lr 1e-4 --save-every 500 --val-batches 50
```

별도 ablation이 필요할 때만 --no-proprio를 사용한다. 처음부터 state를
임의로 0.2배 하는 방법은 사용하지 않는다. 같은 설정으로 평가해야 한다.

출력 폴더는 기존 run을 덮어쓰지 않는다. 반복 실행에는 다른 --out을 사용한다.

## 저장/추론 주의

step 폴더의 lora_adapter만 로딩해서는 6차원 OMX 동작을 얻을 수 없다.
heads.pt의 action_head/proprio_projector 및 run 상위 폴더의 dataset_manifest.json,
omx_oft_runtime, processor를 함께 사용해야 한다. 정규화 역변환은
action = (prediction+1)/2*(max-min)+min이며 상수 차원은 min으로 복원한다.
초기 실제 로봇 실행 전 관절 이름/단위/범위와 기록된 action 의미를 확인한다.
이 패키지는 로봇에 명령을 보내지 않는다.
