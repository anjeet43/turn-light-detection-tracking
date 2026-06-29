from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


CLASS_MAP = {
    "left": 0,
    "right": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert TLD-LOKI COCO annotations into two-class YOLO format."
    )
    parser.add_argument("--src", required=True, help="Path to downloaded TLD-LOKI folder.")
    parser.add_argument(
        "--out",
        default="datasets/night_tail_light",
        help="Output YOLO dataset directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Also copy images with no left/right turn annotation as negative samples.",
    )
    return parser.parse_args()


def coco_bbox_to_yolo(
    bbox: list[float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2) / image_width
    y_center = (y + h / 2) / image_height
    return x_center, y_center, w / image_width, h / image_height


def collect_records(src: Path, include_empty: bool) -> list[tuple[Path, list[str]]]:
    records: list[tuple[Path, list[str]]] = []

    for annotation_path in src.rglob("_annotations.coco.json"):
        with annotation_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}
        images = {image["id"]: image for image in coco.get("images", [])}
        labels_by_image: dict[int, list[str]] = {image_id: [] for image_id in images}

        for ann in coco.get("annotations", []):
            class_name = categories.get(ann.get("category_id"))
            if class_name not in CLASS_MAP:
                continue

            image = images.get(ann.get("image_id"))
            if image is None:
                continue

            yolo_box = coco_bbox_to_yolo(
                ann["bbox"],
                int(image["width"]),
                int(image["height"]),
            )
            class_id = CLASS_MAP[class_name]
            labels_by_image[image["id"]].append(
                f"{class_id} " + " ".join(f"{value:.6f}" for value in yolo_box)
            )

        for image_id, image in images.items():
            labels = labels_by_image[image_id]
            if not labels and not include_empty:
                continue
            image_path = annotation_path.parent / image["file_name"]
            if image_path.exists():
                records.append((image_path, labels))

    return records


def split_records(
    records: list[tuple[Path, list[str]]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, list[str]]]]:
    shuffled = records[:]
    random.Random(seed).shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def safe_output_name(image_path: Path) -> str:
    scenario = image_path.parent.name
    group = image_path.parent.parent.name
    return f"{group}_{scenario}_{image_path.name}"


def write_split(out_dir: Path, split: str, records: list[tuple[Path, list[str]]]) -> None:
    image_dir = out_dir / "images" / split
    label_dir = out_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for image_path, labels in records:
        output_name = safe_output_name(image_path)
        target_image = image_dir / output_name
        target_label = label_dir / f"{Path(output_name).stem}.txt"
        shutil.copy2(image_path, target_image)
        target_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    src = Path(args.src).expanduser()
    out = Path(args.out)

    if not src.exists():
        raise FileNotFoundError(f"TLD-LOKI folder not found: {src}")

    records = collect_records(src, include_empty=args.include_empty)
    if not records:
        raise RuntimeError("No left/right annotations found.")

    splits = split_records(records, args.train_ratio, args.val_ratio, args.seed)
    for split, split_records_ in splits.items():
        write_split(out, split, split_records_)

    print(f"Converted {len(records)} images into {out}")
    for split, split_records_ in splits.items():
        boxes = sum(len(labels) for _, labels in split_records_)
        print(f"{split}: {len(split_records_)} images, {boxes} boxes")


if __name__ == "__main__":
    main()
