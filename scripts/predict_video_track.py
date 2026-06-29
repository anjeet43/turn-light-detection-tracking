from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


CLASS_COLORS = {
    "left_turn_light_on": (0, 255, 255),
    "right_turn_light_on": (0, 255, 0),
    "both_or_hazard": (255, 0, 255),
    "no_turn_signal": (160, 160, 160),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO detection + tracking on a video and smooth light states."
    )
    parser.add_argument("--weights", required=True, help="Trained YOLO weights path.")
    parser.add_argument("--source", required=True, help="Input video path or camera index.")
    parser.add_argument("--out", default="runs/night_tail_light/prediction.mp4")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--window", type=int, default=9, help="Frames for state smoothing.")
    return parser.parse_args()


def majority_state(history: deque[str]) -> str:
    if not history:
        return "unknown"
    counts: dict[str, int] = defaultdict(int)
    for state in history:
        counts[state] += 1
    return max(counts.items(), key=lambda item: item[1])[0]


def draw_label(frame: np.ndarray, text: str, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (x1, y1 - 22), (x1 + max(90, len(text) * 8), y1), color, -1)
    cv2.putText(frame, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    cap.release()

    state_history: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=args.window))

    results = model.track(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        persist=True,
        tracker="bytetrack.yaml",
        stream=True,
        verbose=False,
    )

    for result in results:
        frame = result.orig_img.copy()
        names = result.names
        boxes = result.boxes
        if boxes is None:
            writer.write(frame)
            continue

        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(boxes), -1)
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for track_id, box, cls_id, conf in zip(ids, xyxy, cls_ids, confs):
            x1, y1, x2, y2 = box.tolist()
            label = names[int(cls_id)]
            color = CLASS_COLORS.get(label, (220, 220, 220))

            if track_id >= 0:
                state_history[track_id].append(label)
                smoothed = majority_state(state_history[track_id])
                text = f"id {track_id}: {smoothed} {conf:.2f}"
            else:
                text = f"{label} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, text, x1, max(24, y1), color)

        writer.write(frame)

    writer.release()
    print(f"Saved tracked video to {out_path}")


if __name__ == "__main__":
    main()
