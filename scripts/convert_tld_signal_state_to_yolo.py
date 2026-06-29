from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


CLASS_NAMES = {
    0: "left_turn_light_on",
    1: "right_turn_light_on",
    2: "both_or_hazard",
    3: "no_turn_signal",
}

LOKI_CLASS_MAP = {
    "left": 0,
    "right": 1,
    "go": 3,
    "brake": 3,
}

YT_TURN_SIGNAL_MAP = {
    "left": 0,
    "right": 1,
    "both": 2,
    "off": 3,
}


@dataclass(frozen=True)
class Record:
    image_path: Path
    labels: tuple[str, ...]
    split_key: str
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a four-class rear signal-state YOLO dataset from TLD-LOKI "
            "and TLD-YT annotations."
        )
    )
    parser.add_argument("--loki-src", default="/Users/anjeet/Desktop/TLD-LOKI")
    parser.add_argument("--yt-src", default="/Users/anjeet/Desktop/TLD-YT-part2")
    parser.add_argument("--out", default="datasets/rear_signal_state_4class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--max-off-ratio",
        type=float,
        default=2.0,
        help=(
            "Maximum no_turn_signal boxes relative to left/right/both boxes. "
            "Keeps the off class useful without letting it dominate training."
        ),
    )
    parser.add_argument(
        "--both-oversample",
        type=int,
        default=4,
        help="Duplicate train records containing both_or_hazard this many times.",
    )
    return parser.parse_args()


def coco_bbox_to_yolo(
    bbox: list[float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2) / image_width
    y_center = (y + h / 2) / image_height
    return x_center, y_center, w / image_width, h / image_height


def points_to_yolo(
    points: list[list[float]], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    w = x2 - x1
    h = y2 - y1
    return (x1 + w / 2) / image_width, (y1 + h / 2) / image_height, w / image_width, h / image_height


def label_line(class_id: int, box: tuple[float, float, float, float]) -> str:
    return f"{class_id} " + " ".join(f"{value:.6f}" for value in box)


def collect_loki_records(src: Path) -> list[Record]:
    records: list[Record] = []
    for annotation_path in src.rglob("_annotations.coco.json"):
        with annotation_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}
        images = {image["id"]: image for image in coco.get("images", [])}
        labels_by_image: dict[int, list[str]] = {image_id: [] for image_id in images}

        for ann in coco.get("annotations", []):
            category_name = categories.get(ann.get("category_id"))
            class_id = LOKI_CLASS_MAP.get(category_name)
            if class_id is None:
                continue

            image = images.get(ann.get("image_id"))
            if image is None:
                continue

            box = coco_bbox_to_yolo(ann["bbox"], int(image["width"]), int(image["height"]))
            labels_by_image[image["id"]].append(label_line(class_id, box))

        group = annotation_path.parent.parent.name
        scenario = annotation_path.parent.name
        split_key = f"loki/{group}/{scenario}"
        for image_id, labels in labels_by_image.items():
            if not labels:
                continue
            image_path = annotation_path.parent / images[image_id]["file_name"]
            if image_path.exists():
                records.append(Record(image_path, tuple(labels), split_key, "loki"))

    return records


def collect_yt_records(src: Path) -> list[Record]:
    records: list[Record] = []
    for annotation_path in src.rglob("*.json"):
        with annotation_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        image_path = annotation_path.with_suffix(".jpg")
        if not image_path.exists():
            continue

        image_width = int(data["imageWidth"])
        image_height = int(data["imageHeight"])
        labels: list[str] = []

        for shape in data.get("shapes", []):
            turn_signal = shape.get("attributes", {}).get("turn_signal")
            class_id = YT_TURN_SIGNAL_MAP.get(turn_signal)
            if class_id is None:
                continue

            box = points_to_yolo(shape["points"], image_width, image_height)
            labels.append(label_line(class_id, box))

        if labels:
            part = annotation_path.parent.name
            video = annotation_path.parent.parent.name
            split_key = f"yt/{video}/{part}"
            records.append(Record(image_path, tuple(labels), split_key, "yt"))

    return records


def label_class_ids(record: Record) -> list[int]:
    return [int(label.split()[0]) for label in record.labels]


def balance_off_records(records: list[Record], max_off_ratio: float, seed: int) -> list[Record]:
    positive_records: list[Record] = []
    off_only_records: list[Record] = []
    mixed_records: list[Record] = []

    positive_box_count = 0
    mixed_off_box_count = 0

    for record in records:
        ids = label_class_ids(record)
        has_positive = any(class_id in {0, 1, 2} for class_id in ids)
        has_off = any(class_id == 3 for class_id in ids)

        if has_positive and has_off:
            mixed_records.append(record)
            positive_box_count += sum(class_id in {0, 1, 2} for class_id in ids)
            mixed_off_box_count += sum(class_id == 3 for class_id in ids)
        elif has_positive:
            positive_records.append(record)
            positive_box_count += sum(class_id in {0, 1, 2} for class_id in ids)
        else:
            off_only_records.append(record)

    max_off_boxes = int(positive_box_count * max_off_ratio)
    remaining_off_boxes = max(0, max_off_boxes - mixed_off_box_count)

    randomizer = random.Random(seed)
    randomizer.shuffle(off_only_records)

    selected_off_records: list[Record] = []
    selected_off_boxes = 0
    for record in off_only_records:
        off_boxes = len(record.labels)
        if selected_off_boxes + off_boxes > remaining_off_boxes:
            continue
        selected_off_records.append(record)
        selected_off_boxes += off_boxes

    return positive_records + mixed_records + selected_off_records


def primary_class(record: Record) -> int:
    ids = label_class_ids(record)
    for class_id in (2, 0, 1, 3):
        if class_id in ids:
            return class_id
    return 3


def split_stratified_by_primary_class(
    records: list[Record], train_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[Record]]:
    by_class: dict[int, list[Record]] = {class_id: [] for class_id in CLASS_NAMES}
    for record in records:
        by_class[primary_class(record)].append(record)

    randomizer = random.Random(seed)
    splits: dict[str, list[Record]] = {"train": [], "val": [], "test": []}
    for class_records in by_class.values():
        randomizer.shuffle(class_records)
        train_cutoff = int(len(class_records) * train_ratio)
        val_cutoff = train_cutoff + int(len(class_records) * val_ratio)
        splits["train"].extend(class_records[:train_cutoff])
        splits["val"].extend(class_records[train_cutoff:val_cutoff])
        splits["test"].extend(class_records[val_cutoff:])

    for split_records in splits.values():
        randomizer.shuffle(split_records)
    return splits


def safe_output_name(record: Record, index: int, duplicate_index: int = 0) -> str:
    parent = record.image_path.parent.name
    grandparent = record.image_path.parent.parent.name
    stem = record.image_path.stem
    suffix = record.image_path.suffix.lower()
    duplicate = f"_dup{duplicate_index}" if duplicate_index else ""
    return f"{record.source}_{grandparent}_{parent}_{stem}_{index:06d}{duplicate}{suffix}"


def write_split(out_dir: Path, split: str, records: list[Record], both_oversample: int) -> None:
    image_dir = out_dir / "images" / split
    label_dir = out_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    expanded_records: list[tuple[Record, int]] = [(record, 0) for record in records]
    if split == "train" and both_oversample > 1:
        both_records = [record for record in records if 2 in label_class_ids(record)]
        for duplicate_index in range(1, both_oversample):
            expanded_records.extend((record, duplicate_index) for record in both_records)

    for index, (record, duplicate_index) in enumerate(expanded_records):
        output_name = safe_output_name(record, index, duplicate_index)
        target_image = image_dir / output_name
        target_label = label_dir / f"{Path(output_name).stem}.txt"
        shutil.copy2(record.image_path, target_image)
        target_label.write_text("\n".join(record.labels) + "\n", encoding="utf-8")


def class_counts(records: list[Record]) -> dict[int, int]:
    counts = {class_id: 0 for class_id in CLASS_NAMES}
    for record in records:
        for class_id in label_class_ids(record):
            counts[class_id] += 1
    return counts


def main() -> None:
    args = parse_args()
    loki_src = Path(args.loki_src).expanduser()
    yt_src = Path(args.yt_src).expanduser()
    out = Path(args.out)

    records: list[Record] = []
    if loki_src.exists():
        records.extend(collect_loki_records(loki_src))
    else:
        print(f"Skipping missing TLD-LOKI folder: {loki_src}")

    if yt_src.exists():
        records.extend(collect_yt_records(yt_src))
    else:
        print(f"Skipping missing TLD-YT folder: {yt_src}")

    if not records:
        raise RuntimeError("No usable signal-state records found.")

    balanced_records = balance_off_records(records, args.max_off_ratio, args.seed)
    splits = split_stratified_by_primary_class(
        balanced_records, args.train_ratio, args.val_ratio, args.seed
    )

    for split, split_records in splits.items():
        write_split(out, split, split_records, args.both_oversample)

    print(f"Built dataset at {out}")
    print(f"Records before off balancing: {len(records)}")
    print(f"Records after off balancing: {len(balanced_records)}")
    for split, split_records in splits.items():
        counts = class_counts(split_records)
        print(f"{split}: {len(split_records)} images before train oversampling")
        for class_id, name in CLASS_NAMES.items():
            print(f"  {name}: {counts[class_id]} boxes")


if __name__ == "__main__":
    main()
