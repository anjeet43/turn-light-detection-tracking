from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import cv2


CLASS_MAP = {
    "left": "left_turn_light_on",
    "right": "right_turn_light_on",
    "both": "both_or_hazard",
    "off": "no_turn_signal",
}


@dataclass(frozen=True)
class CropRecord:
    image_path: Path
    box: tuple[int, int, int, int]
    class_name: str
    split_key: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a classification dataset of vehicle/rear crops from TLD-YT."
    )
    parser.add_argument("--src", default="/Users/anjeet/Desktop/TLD-YT-part2")
    parser.add_argument("--out", default="datasets/tld_yt_signal_crops")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--max-off-ratio",
        type=float,
        default=2.0,
        help="Maximum off/no-turn crop count relative to left+right+both crop count.",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.08,
        help="Padding around each vehicle/rear box as fraction of box size.",
    )
    return parser.parse_args()


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def points_to_box(points: list[list[float]], width: int, height: int, padding: float) -> tuple[int, int, int, int]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = box_w * padding
    pad_y = box_h * padding
    return (
        clamp(int(x1 - pad_x), 0, width - 1),
        clamp(int(y1 - pad_y), 0, height - 1),
        clamp(int(x2 + pad_x), 1, width),
        clamp(int(y2 + pad_y), 1, height),
    )


def collect_records(src: Path, padding: float) -> list[CropRecord]:
    records: list[CropRecord] = []
    for json_path in src.rglob("*.json"):
        image_path = json_path.with_suffix(".jpg")
        if not image_path.exists():
            continue

        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        width = int(data["imageWidth"])
        height = int(data["imageHeight"])
        split_key = f"{json_path.parent.parent.name}/{json_path.parent.name}"

        for shape in data.get("shapes", []):
            turn_signal = shape.get("attributes", {}).get("turn_signal")
            class_name = CLASS_MAP.get(turn_signal)
            if class_name is None:
                continue

            box = points_to_box(shape["points"], width, height, padding)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            records.append(CropRecord(image_path, box, class_name, split_key))

    return records


def balance_off(records: list[CropRecord], max_off_ratio: float, seed: int) -> list[CropRecord]:
    positive = [record for record in records if record.class_name != "no_turn_signal"]
    off = [record for record in records if record.class_name == "no_turn_signal"]
    max_off = int(len(positive) * max_off_ratio)
    randomizer = random.Random(seed)
    randomizer.shuffle(off)
    return positive + off[:max_off]


def split_records(
    records: list[CropRecord], train_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[CropRecord]]:
    by_class: dict[str, list[CropRecord]] = {class_name: [] for class_name in CLASS_MAP.values()}
    for record in records:
        by_class[record.class_name].append(record)

    randomizer = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for class_records in by_class.values():
        randomizer.shuffle(class_records)
        train_end = int(len(class_records) * train_ratio)
        val_end = train_end + int(len(class_records) * val_ratio)
        splits["train"].extend(class_records[:train_end])
        splits["val"].extend(class_records[train_end:val_end])
        splits["test"].extend(class_records[val_end:])

    for split_records_ in splits.values():
        randomizer.shuffle(split_records_)
    return splits


def save_crops(out: Path, splits: dict[str, list[CropRecord]]) -> None:
    counters: dict[str, int] = {class_name: 0 for class_name in CLASS_MAP.values()}

    for split, records in splits.items():
        for record in records:
            image = cv2.imread(str(record.image_path))
            if image is None:
                continue

            x1, y1, x2, y2 = record.box
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            class_dir = out / split / record.class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            index = counters[record.class_name]
            counters[record.class_name] += 1
            output_name = f"{record.image_path.parent.parent.name}_{record.image_path.parent.name}_{record.image_path.stem}_{index:06d}.jpg"
            cv2.imwrite(str(class_dir / output_name), crop)


def print_counts(splits: dict[str, list[CropRecord]]) -> None:
    for split, records in splits.items():
        counts = {class_name: 0 for class_name in CLASS_MAP.values()}
        for record in records:
            counts[record.class_name] += 1
        print(split, len(records), counts)


def main() -> None:
    args = parse_args()
    src = Path(args.src).expanduser()
    out = Path(args.out)
    if not src.exists():
        raise FileNotFoundError(f"Source folder not found: {src}")

    records = collect_records(src, args.padding)
    balanced = balance_off(records, args.max_off_ratio, args.seed)
    splits = split_records(balanced, args.train_ratio, args.val_ratio, args.seed)
    save_crops(out, splits)

    print(f"Collected {len(records)} crops")
    print(f"Balanced to {len(balanced)} crops")
    print(f"Saved crop classification dataset to {out}")
    print_counts(splits)


if __name__ == "__main__":
    main()
