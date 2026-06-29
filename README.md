# Turn Light Detection and Tracking

This project detects visible vehicle turn indicators from images and road videos. The final model is focused on the professor-scoped task: detecting only left and right turn lights.

## Final Model

The selected model is a YOLO11n object detector trained for two classes:

```text
0: left_turn_light_on
1: right_turn_light_on
```

The final weights are expected at:

```text
models/yolo11n_left_right_plus_pseudo_best.pt
```

## Why This Approach

Turn lights are difficult because they are small, sometimes blurred, and easily confused with brake lights, tail lights, reflections, street lights, and traffic signals. A simple four-class whole-vehicle state model was tested, but the best practical result came from a focused two-class detector plus video-frame smoothing.

The final method uses:

1. YOLO11n object detection.
2. COCO-to-YOLO conversion for the TLD-LOKI dataset.
3. Two classes only: left indicator on and right indicator on.
4. Pseudo-labeled frames from test videos to adapt the detector to real road footage.
5. Confidence, region, and size filtering during video inference.
6. Temporal smoothing across nearby frames to reduce one-frame mistakes.

## Dataset

The base dataset used for training was TLD-LOKI, converted from COCO format to YOLO format. Only left and right turn-light annotations were kept.

The final fine-tuning dataset also included pseudo-labeled frames generated from project test videos.

Final dataset summary:

```text
train images: 4331
val images:   541
test images:  544

left_turn_light_on labels:  3186
right_turn_light_on labels: 2803
```

The dataset itself is not included in this GitHub repository because it is large. Put the prepared YOLO dataset here before training:

```text
datasets/first_model_plus_pseudo/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Each YOLO label file uses this format:

```text
class_id x_center y_center width height
```

All box coordinates are normalized between 0 and 1.

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

To train the original two-class model:

```bash
yolo train \
  model=yolo11n.pt \
  data=configs/night_tail_light.yaml \
  epochs=50 \
  imgsz=640 \
  batch=4 \
  device=cpu \
  project=runs/baseline \
  name=yolo11n_left_right
```

To fine-tune the final model using the pseudo-labeled merged dataset:

```bash
yolo train \
  model=runs/detect/runs/baseline/yolo11n_left_right/weights/best.pt \
  data=configs/first_model_plus_pseudo.yaml \
  epochs=25 \
  imgsz=960 \
  batch=4 \
  device=cpu \
  project=runs/baseline \
  name=yolo11n_left_right_plus_pseudo
```

## Final Validation Result

The final fine-tuned model achieved:

```text
Precision:  0.917
Recall:     0.905
mAP50:      0.956
mAP50-95:   0.870
```

These numbers are validation metrics on the prepared YOLO dataset. Real road video performance should also be checked visually because turn-signal detection depends on blinking behavior across time.

## Run On Images

```bash
yolo predict \
  model=models/yolo11n_left_right_plus_pseudo_best.pt \
  source=path/to/images \
  conf=0.45 \
  imgsz=960 \
  save=True
```

## Run On Video

Use the custom video script for filtering and smoothing:

```bash
python scripts/predict_signal_video.py \
  --weights models/yolo11n_left_right_plus_pseudo_best.pt \
  --source path/to/video.mp4 \
  --out runs/predict/video_output.mp4 \
  --conf 0.45 \
  --imgsz 960 \
  --window 7 \
  --min-area-frac 0.002 \
  --roi-y-min-frac 0.35
```

## Useful Scripts

```text
scripts/convert_tld_loki_to_yolo.py       Convert TLD-LOKI COCO annotations to YOLO format
scripts/build_pseudo_yolo_from_video.py   Generate pseudo-labels from video predictions
scripts/merge_yolo_datasets.py            Merge original and pseudo-labeled YOLO datasets
scripts/predict_signal_video.py           Run final model on videos with filtering and smoothing
scripts/extract_frames.py                 Extract frames from videos
scripts/validate_yolo_dataset.py          Check YOLO dataset structure
```

## Project Limitation

The model detects when a left or right turn light is visibly on. It does not directly classify the full vehicle state as brake, hazard, off, or driving. For real videos, a signal event should be interpreted using multiple frames because indicators blink on and off.

## Future Work

Improve the project by adding more real night, rain, and fog videos; verifying predictions manually; and training with more diverse real road scenes. The best next improvement is not a more complicated model, but cleaner real-world data with correct left/right labels.
