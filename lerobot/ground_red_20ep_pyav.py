from pathlib import Path
import shutil
import av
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

model = YOLO(str(WEIGHTS))
print("YOLO classes:", model.names)

RED_ID = next(
    int(k) for k, v in model.names.items()
    if "red" in str(v).lower()
)

device = 0 if torch.cuda.is_available() else "cpu"
print("YOLO device:", device)

if DST.exists():
    shutil.rmtree(DST)

shutil.copytree(SRC, DST)

videos = sorted(SRC.glob("videos/**/*.mp4"))
print("video files:", len(videos))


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


for vi, src_video in enumerate(videos, 1):
    rel = src_video.relative_to(SRC)
    dst_video = DST / rel
    tmp_video = dst_video.with_name(dst_video.stem + "_tmp.mp4")

    print(f"\n[{vi}/{len(videos)}] {rel}")

    inp = av.open(str(src_video))
    in_stream = inp.streams.video[0]

    width = in_stream.width
    height = in_stream.height

    out = av.open(str(tmp_video), mode="w")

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

        rgb = frame.to_ndarray(format="rgb24")
        bgr = rgb[:, :, ::-1].copy()

        results = model.predict(
            bgr,
            conf=CONF,
            verbose=False,
            device=device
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
            bbox = expand_box(best_box, width, height)
            last_box = bbox
            missing = 0

        elif last_box is not None and missing < FALLBACK_FRAMES:
            bbox = last_box
            missing += 1

        else:
            bbox = None
            missing += 1

        if bbox is not None:
            x1, y1, x2, y2 = bbox

            grounded = (
                rgb.astype(np.float32) * BG_SCALE
            ).astype(np.uint8)

            grounded[y1:y2, x1:x2] = rgb[y1:y2, x1:x2]

        else:
            grounded = rgb

        out_frame = av.VideoFrame.from_ndarray(
            grounded,
            format="rgb24"
        )

        for packet in out_stream.encode(out_frame):
            out.mux(packet)

        count += 1

        if count % 100 == 0:
            print("frames:", count)

    for packet in out_stream.encode():
        out.mux(packet)

    inp.close()
    out.close()

    tmp_video.replace(dst_video)

    print("done:", count, "frames")

print("\nGROUNDING COMPLETE")
print("Output:", DST)
