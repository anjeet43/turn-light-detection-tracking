from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple YOLO-format datasets.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    return parser.parse_args()


def copy_dataset(source: Path, out: Path, source_index: int) -> tuple[int, int]:
    image_count = 0
    label_count = 0

    for split in SPLITS:
        source_image_dir = source / "images" / split
        source_label_dir = source / "labels" / split
        if not source_image_dir.exists() or not source_label_dir.exists():
            continue

        out_image_dir = out / "images" / split
        out_label_dir = out / "labels" / split
        out_image_dir.mkdir(parents=True, exist_ok=True)
        out_label_dir.mkdir(parents=True, exist_ok=True)

        for image_path in source_image_dir.iterdir():
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue

            label_path = source_label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue

            output_stem = f"s{source_index}_{image_path.stem}"
            output_image = out_image_dir / f"{output_stem}{image_path.suffix.lower()}"
            output_label = out_label_dir / f"{output_stem}.txt"

            shutil.copy2(image_path, output_image)
            shutil.copy2(label_path, output_label)
            image_count += 1
            label_count += 1

    return image_count, label_count


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    sources = [Path(source) for source in args.sources]

    total_images = 0
    total_labels = 0
    for index, source in enumerate(sources):
        if not source.exists():
            raise FileNotFoundError(f"Source dataset not found: {source}")
        image_count, label_count = copy_dataset(source, out, index)
        total_images += image_count
        total_labels += label_count
        print(f"{source}: {image_count} images, {label_count} labels")

    print(f"Merged into {out}: {total_images} images, {total_labels} labels")


if __name__ == "__main__":
    main()
