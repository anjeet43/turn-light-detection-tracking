from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from a driving video.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--out-dir", required=True, help="Directory for extracted JPGs.")
    parser.add_argument("--every", type=int, default=10, help="Save every Nth frame.")
    parser.add_argument("--prefix", default=None, help="Optional filename prefix.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    prefix = args.prefix or video_path.stem
    frame_idx = 0
    saved = 0

    with tqdm(total=total, desc="Extracting frames") as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % args.every == 0:
                out_path = out_dir / f"{prefix}_{frame_idx:08d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved += 1
            frame_idx += 1
            pbar.update(1)

    cap.release()
    print(f"Saved {saved} frames to {out_dir}")


if __name__ == "__main__":
    main()
