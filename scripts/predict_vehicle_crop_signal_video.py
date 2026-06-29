from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

COLORS = {
    "left_turn_light_on": (0, 255, 255),
    "right_turn_light_on": (0, 255, 0),
    "both_or_hazard": (255, 0, 255),
    "no_turn_signal": (160, 160, 160),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect/track vehicles, classify each vehicle crop, and save an annotated video."
    )
    parser.add_argument("--detector", default="yolo11n.pt", help="COCO vehicle detector weights.")
    parser.add_argument("--classifier", required=True, help="Crop signal classifier weights.")
    parser.add_argument("--source", required=True, help="Input video.")
    parser.add_argument("--out", required=True, help="Output video path.")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--cls-conf", type=float, default=0.0)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--window", type=int, default=9, help="Temporal smoothing window per track.")
    parser.add_argument("--hide-no-turn", action="store_true")
    parser.add_argument(
        "--min-area-frac",
        type=float,
        default=0.003,
        help="Ignore vehicle boxes smaller than this fraction of frame area.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional debug limit. 0 means process the full video.",
    )
    return parser.parse_args()


def majority(history: deque[str]) -> str:
    return Counter(history).most_common(1)[0][0]


def draw_label(frame: np.ndarray, box: tuple[int, int, int, int], text: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    y = max(24, y1)
    cv2.rectangle(frame, (x1, y - 24), (x1 + max(180, len(text) * 9), y), color, -1)
    cv2.putText(frame, text, (x1 + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)


def crop_vehicle(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * 0.04)
    pad_y = int((y2 - y1) * 0.04)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def main() -> None:
    args = parse_args()
    detector = YOLO(args.detector)
    classifier = YOLO(args.classifier)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source video: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = width * height
    cap.release()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=args.window))

    results = detector.track(
        source=args.source,
        conf=args.det_conf,
        imgsz=args.imgsz,
        persist=True,
        tracker="bytetrack.yaml",
        stream=True,
        verbose=False,
        classes=sorted(VEHICLE_CLASS_IDS),
    )

    processed = 0
    for result in results:
        frame = result.orig_img.copy()
        boxes = result.boxes
        if boxes is None:
            writer.write(frame)
            continue

        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(boxes), -1)
        xyxy = boxes.xyxy.cpu().numpy().astype(int)

        for track_id, raw_box in zip(ids, xyxy):
            x1, y1, x2, y2 = [int(value) for value in raw_box.tolist()]
            if ((x2 - x1) * (y2 - y1)) / frame_area < args.min_area_frac:
                continue

            crop = crop_vehicle(frame, (x1, y1, x2, y2))
            if crop is None:
                continue

            cls_result = classifier.predict(crop, verbose=False)[0]
            probs = cls_result.probs
            class_id = int(probs.top1)
            conf = float(probs.top1conf)
            label = cls_result.names[class_id]
            if conf < args.cls_conf:
                continue

            stable_id = int(track_id) if track_id >= 0 else -1
            if stable_id >= 0:
                histories[stable_id].append(label)
                label_to_draw = majority(histories[stable_id])
                text = f"id {stable_id}: {label_to_draw} {conf:.2f}"
            else:
                label_to_draw = label
                text = f"{label_to_draw} {conf:.2f}"

            if args.hide_no_turn and label_to_draw == "no_turn_signal":
                continue

            draw_label(frame, (x1, y1, x2, y2), text, COLORS.get(label_to_draw, (255, 255, 255)))

        writer.write(frame)
        processed += 1
        if args.max_frames and processed >= args.max_frames:
            break

    writer.release()
    print(f"Saved video to {out_path}")


if __name__ == "__main__":
    main()
