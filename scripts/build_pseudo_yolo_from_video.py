from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


CLASS_NAMES = {
    0: "left_turn_light_on",
    1: "right_turn_light_on",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create high-confidence pseudo-label YOLO data from a video."
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="datasets/pseudo_first_model")
    parser.add_argument("--every", type=int, default=15)
    parser.add_argument("--conf", type=float, default=0.65)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--min-area-frac", type=float, default=0.002)
    parser.add_argument("--roi-y-min-frac", type=float, default=0.35)
    parser.add_argument("--roi-x-min-frac", type=float, default=0.0)
    parser.add_argument("--roi-x-max-frac", type=float, default=1.0)
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def yolo_line(class_id: int, box: list[float], frame_width: int, frame_height: int) -> str:
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    x_center = x1 + box_width / 2
    y_center = y1 + box_height / 2
    return (
        f"{class_id} "
        f"{x_center / frame_width:.6f} "
        f"{y_center / frame_height:.6f} "
        f"{box_width / frame_width:.6f} "
        f"{box_height / frame_height:.6f}"
    )


def keep_box(
    box: list[float],
    frame_width: int,
    frame_height: int,
    min_area_frac: float,
    roi_y_min_frac: float,
    roi_x_min_frac: float,
    roi_x_max_frac: float,
) -> bool:
    x1, y1, x2, y2 = box
    area_frac = ((x2 - x1) * (y2 - y1)) / (frame_width * frame_height)
    center_x_frac = ((x1 + x2) / 2) / frame_width
    center_y_frac = ((y1 + y2) / 2) / frame_height
    return (
        area_frac >= min_area_frac
        and center_y_frac >= roi_y_min_frac
        and roi_x_min_frac <= center_x_frac <= roi_x_max_frac
    )


def split_records(records: list[tuple[Path, Path]], seed: int = 42) -> dict[str, list[tuple[Path, Path]]]:
    shuffled = records[:]
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.8)
    val_end = int(len(shuffled) * 0.9)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    video_path = Path(args.video)
    out = Path(args.out)
    tmp_images = out / "_tmp_images"
    tmp_labels = out / "_tmp_labels"
    tmp_images.mkdir(parents=True, exist_ok=True)
    tmp_labels.mkdir(parents=True, exist_ok=True)

    prefix = args.prefix or video_path.stem
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_index = 0
    kept = 0
    records: list[tuple[Path, Path]] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % args.every != 0:
            frame_index += 1
            continue

        frame_height, frame_width = frame.shape[:2]
        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        labels: list[str] = []
        if result.boxes is not None:
            for box, cls_id in zip(result.boxes.xyxy, result.boxes.cls):
                class_id = int(cls_id)
                raw_box = [float(value) for value in box.tolist()]
                if class_id not in CLASS_NAMES:
                    continue
                if not keep_box(
                    raw_box,
                    frame_width,
                    frame_height,
                    args.min_area_frac,
                    args.roi_y_min_frac,
                    args.roi_x_min_frac,
                    args.roi_x_max_frac,
                ):
                    continue
                labels.append(yolo_line(class_id, raw_box, frame_width, frame_height))

        if labels:
            image_path = tmp_images / f"{prefix}_{frame_index:08d}.jpg"
            label_path = tmp_labels / f"{prefix}_{frame_index:08d}.txt"
            cv2.imwrite(str(image_path), frame)
            label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
            records.append((image_path, label_path))
            kept += 1

        frame_index += 1

    cap.release()

    splits = split_records(records)
    for split, split_records_ in splits.items():
        image_dir = out / "images" / split
        label_dir = out / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image_path, label_path in split_records_:
            shutil.copy2(image_path, image_dir / image_path.name)
            shutil.copy2(label_path, label_dir / label_path.name)

    print(f"Processed {frame_index} frames")
    print(f"Kept {kept} pseudo-labeled frames in {out}")
    for split, split_records_ in splits.items():
        print(f"{split}: {len(split_records_)} images")


if __name__ == "__main__":
    main()
