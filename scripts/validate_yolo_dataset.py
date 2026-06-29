from __future__ import annotations

import argparse
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a YOLO-format dataset quickly.")
    parser.add_argument("--data", default="configs/night_tail_light.yaml")
    return parser.parse_args()


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        if yaml is not None:
            return yaml.safe_load(f)

        config: dict[str, str] = {}
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("names:"):
                continue
            if ":" not in stripped:
                continue
            key, value = stripped.split(":", 1)
            if key in {"path", "train", "val", "test"}:
                config[key] = value.strip()
        return config


def check_split(root: Path, image_rel: str) -> tuple[int, int, list[str]]:
    image_dir = root / image_rel
    label_dir = root / image_rel.replace("images", "labels", 1)
    images = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    missing = []
    for image in images:
        label = label_dir / f"{image.stem}.txt"
        if not label.exists():
            missing.append(image.name)
    return len(images), len(missing), missing[:10]


def main() -> None:
    args = parse_args()
    config_path = Path(args.data)
    config = read_yaml(config_path)
    root = Path(config["path"])

    for split in ("train", "val", "test"):
        if split not in config:
            continue
        total, missing_count, examples = check_split(root, config[split])
        print(f"{split}: {total} images, {missing_count} missing labels")
        if examples:
            print(f"  examples: {examples}")


if __name__ == "__main__":
    main()
