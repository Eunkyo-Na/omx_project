from pathlib import Path
import shutil

import av
import cv2
import numpy as np
import torch
from ultralytics import YOLO


SRC = Path("/workspace/lerobot/datasets/omx_red_20ep")
DST = Path("/workspace/lerobot/datasets/omx_red_20ep_yolo_hsv_grounded")
WEIGHTS = Path(
    "/workspace/lerobot/yolo_rgb/runs/rgb_detector_v2/weights/best.pt"
)

YOLO_CONF = 0.10
BG_SCALE = 0.10
EXPAND = 0.20
FALLBACK_FRAMES = 5

# 너무 작은 빨간 잡음 제거
HSV_MIN_AREA = 250


print("Loading YOLO:", WEIGHTS)

model = YOLO(str(WEIGHTS))

print("YOLO classes:", model.names)

RED_ID = next(
    int(k)
    for k, v in model.names.items()
    if "red" in str(v).lower()
)

device = 0 if torch.cuda.is_available() else "cpu"

print("YOLO device:", device)


# --------------------------------------------------
# bbox 확장
# --------------------------------------------------
def expand_box(box, w, h):
    x1, y1, x2, y2 = map(float, box)

    bw = x2 - x1
    bh = y2 - y1

    x1 -= bw * EXPAND / 2
    x2 += bw * EXPAND / 2
    y1 -= bh * EXPAND / 2
    y2 += bh * EXPAND / 2

    return (
        max(0, int(x1)),
        max(0, int(y1)),
        min(w, int(x2)),
        min(h, int(y2)),
    )


# --------------------------------------------------
# HSV Red fallback
# --------------------------------------------------
def detect_red_hsv(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Red는 HSV hue 양 끝에 걸침
    lower1 = np.array([0, 80, 70], dtype=np.uint8)
    upper1 = np.array([12, 255, 255], dtype=np.uint8)

    lower2 = np.array([168, 80, 70], dtype=np.uint8)
    upper2 = np.array([179, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)

    mask = cv2.bitwise_or(mask1, mask2)

    # 작은 노이즈 제거 + 영역 연결
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contours = [
        c for c in contours
        if cv2.contourArea(c) >= HSV_MIN_AREA
    ]

    if not contours:
        return None

    # 가장 큰 red 영역 사용
    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)

    return np.array([
        x,
        y,
        x + w,
        y + h
    ], dtype=np.float32)


# --------------------------------------------------
# Dataset 복사
# --------------------------------------------------
if DST.exists():
    shutil.rmtree(DST)

print("Copying dataset...")
shutil.copytree(SRC, DST)

videos = sorted(
    SRC.glob("videos/**/*.mp4")
)

print("video files:", len(videos))


# 전체 통계
total_frames = 0
yolo_frames = 0
hsv_frames = 0
fallback_frames = 0
original_frames = 0


for vi, src_video in enumerate(videos, 1):

    rel = src_video.relative_to(SRC)

    dst_video = DST / rel

    tmp_video = dst_video.with_name(
        dst_video.stem + "_tmp.mp4"
    )

    print(
        f"\n[{vi}/{len(videos)}] {rel}"
    )

    inp = av.open(str(src_video))

    in_stream = inp.streams.video[0]

    width = in_stream.width
    height = in_stream.height

    out = av.open(
        str(tmp_video),
        mode="w"
    )

    out_stream = out.add_stream(
        "libsvtav1",
        rate=in_stream.average_rate
    )

    out_stream.width = width
    out_stream.height = height
    out_stream.pix_fmt = "yuv420p"

    last_box = None
    missing = 0

    count = 0

    for frame in inp.decode(in_stream):

        rgb = frame.to_ndarray(
            format="rgb24"
        )

        # ------------------------------
        # 1. YOLO
        # ------------------------------
        bgr = rgb[:, :, ::-1].copy()

        result = model.predict(
            bgr,
            conf=YOLO_CONF,
            verbose=False,
            device=device
        )[0]

        best_box = None
        best_conf = -1.0

        if result.boxes is not None:

            for box in result.boxes:

                cls_id = int(
                    box.cls[0].item()
                )

                conf = float(
                    box.conf[0].item()
                )

                if (
                    cls_id == RED_ID
                    and conf > best_conf
                ):
                    best_conf = conf

                    best_box = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                    )

        # ------------------------------
        # 2. YOLO 성공
        # ------------------------------
        if best_box is not None:

            bbox = expand_box(
                best_box,
                width,
                height
            )

            last_box = bbox
            missing = 0

            source = "YOLO"
            yolo_frames += 1

        # ------------------------------
        # 3. HSV fallback
        # ------------------------------
        else:

            hsv_box = detect_red_hsv(rgb)

            if hsv_box is not None:

                bbox = expand_box(
                    hsv_box,
                    width,
                    height
                )

                last_box = bbox
                missing = 0

                source = "HSV"
                hsv_frames += 1

            # --------------------------
            # 4. 이전 bbox 잠깐 유지
            # --------------------------
            elif (
                last_box is not None
                and missing < FALLBACK_FRAMES
            ):

                bbox = last_box
                missing += 1

                source = "FALLBACK"
                fallback_frames += 1

            # --------------------------
            # 5. 아무것도 못 찾음
            # --------------------------
            else:

                bbox = None
                missing += 1

                source = "ORIGINAL"
                original_frames += 1

        # ------------------------------
        # Grounding 생성
        # ------------------------------
        if bbox is not None:

            x1, y1, x2, y2 = bbox

            grounded = (
                rgb.astype(np.float32)
                * BG_SCALE
            ).astype(np.uint8)

            grounded[
                y1:y2,
                x1:x2
            ] = rgb[
                y1:y2,
                x1:x2
            ]

        else:

            grounded = rgb

        out_frame = (
            av.VideoFrame.from_ndarray(
                grounded,
                format="rgb24"
            )
        )

        for packet in out_stream.encode(
            out_frame
        ):
            out.mux(packet)

        count += 1
        total_frames += 1

        if count % 100 == 0:
            print(
                f"frames: {count} | "
                f"YOLO={yolo_frames} "
                f"HSV={hsv_frames} "
                f"fallback={fallback_frames} "
                f"original={original_frames}"
            )

    # encoder flush
    for packet in out_stream.encode():
        out.mux(packet)

    inp.close()
    out.close()

    tmp_video.replace(dst_video)

    print(
        "done:",
        count,
        "frames"
    )


print("\n============================")
print("GROUNDING COMPLETE")
print("============================")

print("Total frames :", total_frames)
print("YOLO         :", yolo_frames)
print("HSV fallback :", hsv_frames)
print("BBox fallback:", fallback_frames)
print("Original     :", original_frames)

if total_frames:

    grounded_count = (
        yolo_frames
        + hsv_frames
        + fallback_frames
    )

    print(
        "Grounded rate:",
        f"{100 * grounded_count / total_frames:.2f}%"
    )

print("Output:", DST)
