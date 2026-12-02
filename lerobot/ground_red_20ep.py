from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np
import torch
from ultralytics import YOLO

SRC = Path("/workspace/lerobot/datasets/omx_red_20ep")
DST = Path("/workspace/lerobot/datasets/omx_red_20ep_yolo_grounded")
WEIGHTS = Path("/workspace/lerobot/yolo_rgb/runs/rgb_detector_v2/weights/best.pt")

CONF = 0.35
BG_SCALE = 0.10
EXPAND = 0.20
FALLBACK_FRAMES = 5

print("Loading YOLO:", WEIGHTS)
model = YOLO(str(WEIGHTS))
print("YOLO classes:", model.names)

red_ids = [
    int(k) for k, v in model.names.items()
    if "red" in str(v).lower()
]

if not red_ids:
    raise RuntimeError(f"'red' class not found. model.names={model.names}")

RED_ID = red_ids[0]
print("RED_ID =", RED_ID, "name =", model.names[RED_ID])

if DST.exists():
    shutil.rmtree(DST)

print("Copying dataset...")
shutil.copytree(SRC, DST)

video_files = sorted(SRC.glob("videos/**/*.mp4"))
print("video files =", len(video_files))

device = 0 if torch.cuda.is_available() else "cpu"
print("YOLO device =", device)


def expand_box(box, w, h, ratio):
    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    x1 -= bw * ratio / 2
    x2 += bw * ratio / 2
    y1 -= bh * ratio / 2
    y2 += bh * ratio / 2

    return (
        max(0, int(x1)),
        max(0, int(y1)),
        min(w, int(x2)),
        min(h, int(y2)),
    )


for vi, src_video in enumerate(video_files, 1):
    rel = src_video.relative_to(SRC)
    dst_video = DST / rel
    tmp_video = dst_video.with_name(dst_video.stem + "_ground_tmp.mp4")

    print(f"\n[{vi}/{len(video_files)}] {rel}")

    cap = cv2.VideoCapture(str(src_video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {src_video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libsvtav1",
        "-pix_fmt", "yuv420p",
        "-crf", "30",
        "-preset", "8",
        "-movflags", "+faststart",
        str(tmp_video),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    last_box = None
    missing_count = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(
            source=frame,
            conf=CONF,
            verbose=False,
            device=device,
        )

        best_box = None
        best_conf = -1.0

        boxes = results[0].boxes

        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())

                if cls_id == RED_ID and conf > best_conf:
                    best_conf = conf
                    best_box = box.xyxy[0].cpu().numpy()

        if best_box is not None:
            bbox = expand_box(best_box, width, height, EXPAND)
            last_box = bbox
            missing_count = 0

        elif last_box is not None and missing_count < FALLBACK_FRAMES:
            bbox = last_box
            missing_count += 1

        else:
            bbox = None
            missing_count += 1

        if bbox is not None:
            x1, y1, x2, y2 = bbox

            grounded = (
                frame.astype(np.float32) * BG_SCALE
            ).astype(np.uint8)

            grounded[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

        else:
            grounded = frame

        proc.stdin.write(grounded.tobytes())

        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"  {frame_idx}/{total}")

    cap.release()

    proc.stdin.close()
    ret = proc.wait()

    if ret != 0:
        raise RuntimeError(f"ffmpeg failed: {src_video}")

    tmp_video.replace(dst_video)

    print("  done:", frame_idx, "frames")

print("\nGROUNDING COMPLETE")
print("Output:", DST)
