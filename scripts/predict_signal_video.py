from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path

import cv2
from ultralytics import YOLO


COLORS = {
    "left_turn_light_on": (0, 255, 255),
    "right_turn_light_on": (0, 255, 0),
    "both_or_hazard": (255, 0, 255),
    "no_turn_signal": (160, 160, 160),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run signal-state prediction on a video with optional label correction."
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument(
        "--swap-left-right",
        action="store_true",
        help="Swap left_turn_light_on and right_turn_light_on at output time.",
    )
    parser.add_argument(
        "--hide-no-turn",
        action="store_true",
        help="Do not draw no_turn_signal boxes in the output video.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        help="Temporal majority window for the global signal label.",
    )
    parser.add_argument(
        "--min-area-frac",
        type=float,
        default=0.0,
        help="Ignore boxes smaller than this fraction of the frame area.",
    )
    parser.add_argument(
        "--roi-y-min-frac",
        type=float,
        default=0.0,
        help="Ignore boxes whose center is above this fraction of frame height.",
    )
    parser.add_argument(
        "--roi-x-min-frac",
        type=float,
        default=0.0,
        help="Ignore boxes whose center is left of this fraction of frame width.",
    )
    parser.add_argument(
        "--roi-x-max-frac",
        type=float,
        default=1.0,
        help="Ignore boxes whose center is right of this fraction of frame width.",
    )
    return parser.parse_args()


def corrected_label(label: str, swap_left_right: bool) -> str:
    if not swap_left_right:
        return label
    if label == "left_turn_light_on":
        return "right_turn_light_on"
    if label == "right_turn_light_on":
        return "left_turn_light_on"
    return label


def majority(labels: deque[str]) -> str | None:
    if not labels:
        return None
    return Counter(labels).most_common(1)[0][0]


def draw_box(frame, box, label: str, conf: float) -> None:
    x1, y1, x2, y2 = [int(v) for v in box]
    color = COLORS.get(label, (255, 255, 255))
    text = f"{label} {conf:.2f}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text_y = max(22, y1)
    cv2.rectangle(frame, (x1, text_y - 22), (x1 + max(180, len(text) * 9), text_y), color, -1)
    cv2.putText(frame, text, (x1 + 4, text_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    recent_global_labels: deque[str] = deque(maxlen=args.window)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        stream=True,
        verbose=False,
    )

    for result in results:
        frame = result.orig_img.copy()
        frame_labels: list[str] = []
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w

        if result.boxes is not None:
            for box, cls_id, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                x1, y1, x2, y2 = box.tolist()
                box_area_frac = ((x2 - x1) * (y2 - y1)) / frame_area
                center_x_frac = ((x1 + x2) / 2) / frame_w
                center_y_frac = ((y1 + y2) / 2) / frame_h
                if box_area_frac < args.min_area_frac:
                    continue
                if center_y_frac < args.roi_y_min_frac:
                    continue
                if center_x_frac < args.roi_x_min_frac or center_x_frac > args.roi_x_max_frac:
                    continue

                raw_label = result.names[int(cls_id)]
                label = corrected_label(raw_label, args.swap_left_right)
                if args.hide_no_turn and label == "no_turn_signal":
                    continue
                frame_labels.append(label)
                draw_box(frame, box.tolist(), label, float(conf))

        signal_labels = [label for label in frame_labels if label != "no_turn_signal"]
        if signal_labels:
            recent_global_labels.append(Counter(signal_labels).most_common(1)[0][0])
        smoothed = majority(recent_global_labels)
        if smoothed is not None:
            cv2.putText(
                frame,
                f"smoothed: {smoothed}",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                COLORS.get(smoothed, (255, 255, 255)),
                2,
            )

        writer.write(frame)

    writer.release()
    print(f"Saved video to {out_path}")


if __name__ == "__main__":
    main()
