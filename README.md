# Object Detection + Distance Estimation for Robotics Navigation
NAME: AVANTHIKA BINU
G-mail:avanthikabinu@gmail.com


> Fine-tuned YOLOv8 · Geometry-based Distance Estimation · Edge Optimization · Extra Credit: Epipolar, BEV, Optical Flow

---

## 🗂️ Project Structure

```
robotics_nav/
├── data/
│   └── dataset.py           # AHRV COCO → YOLO converter
├── models/
│   └── detector.py          # YOLOv8 fine-tuning wrapper
├── distance/
│   ├── estimator.py         # Pinhole camera distance estimation
│   └── calibration.py       # Camera calibration utilities
├── optimization/
│   ├── quantize.py          # INT8 / FP16 / ONNX / TorchScript
│   ├── prune.py             # Unstructured + Structured pruning
│   └── benchmark.py         # FPS benchmark CPU vs GPU
├── extras/                  # Extra credit
│   ├── epipolar.py          # Disparity-depth, Fundamental Matrix
│   ├── homography.py        # Bird's-Eye View transform
│   └── optical_flow.py      # Lucas-Kanade + Farneback tracking
├── utils/
│   ├── visualize.py         # Annotated bounding box rendering
│   └── metrics.py           # mAP + FPS logging
├── train.py                 # ▶ Main training script
├── infer.py                 # ▶ Inference + annotation script
├── optimize.py              # ▶ Full optimization pipeline
├── config.yaml              # Centralized configuration
└── requirements.txt
```

---

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 📥 Dataset Setup

1. Download **AHRV dataset** from [zenodo.org/records/22914618](https://zenodo.org/records/22914618)
2. Download `ahrv_dataset_v100.zip` and extract to `data/ahrv_dataset_v100/`

Expected structure:
```
data/ahrv_dataset_v100/
├── train/
│   ├── images/
│   └── labels.json       ← COCO format
├── val/
│   ├── images/
│   └── labels.json
└── test/
    ├── images/
    └── labels.json
```

The dataset will be **automatically converted** to YOLO format when you run `train.py`.

---

## 🚀 Run Order

### Step 1 — Train
```bash
python train.py
# Custom options:
python train.py --model yolov8s.pt --epochs 100 --device cuda
```

### Step 2 — Inference + Distance Estimation
```bash
# Single image
python infer.py --source path/to/image.jpg --show --save

# Video file
python infer.py --source path/to/video.mp4 --show --save

# Webcam
python infer.py --source 0 --show

# Directory of images
python infer.py --source data/ahrv_dataset_v100/test/images --save

# With Bird's-Eye View
python infer.py --source path/to/video.mp4 --bev --show

# With Optical Flow tracking
python infer.py --source path/to/video.mp4 --flow --show
```

### Step 3 — Optimize (Quantize + Prune + Benchmark)
```bash
python optimize.py

# Skip specific steps
python optimize.py --skip-prune
python optimize.py --skip-bench
```

---

## 📐 Distance Estimation

Uses the **pinhole camera model**:

```
distance = (real_height_m × focal_length_px) / pixel_height
```

Annotation format on bounding boxes:
```
Cone, 1.5m [0.92]
Barrier, 3.2m [0.87]
Sign, 5.0m [0.78]
```

Camera parameters are set in `config.yaml` under `distance:`.
For best results, calibrate your camera using `distance/calibration.py`.

---

## ⚡ Optimization Results (Example)

| Configuration           | Device | FPS    | Latency (ms) |
|-------------------------|--------|--------|-------------|
| YOLOv8n FP32 (baseline) | CPU    | ~15    | ~67         |
| YOLOv8n FP32 (baseline) | GPU    | ~120   | ~8          |
| YOLOv8n INT8 Dynamic    | CPU    | ~25    | ~40         |
| YOLOv8n Pruned 30%      | CPU    | ~20    | ~50         |

---

## 🎁 Extra Credit

| Feature | Module | Command |
|---------|--------|---------|
| Epipolar Geometry | `extras/epipolar.py` | `python -m extras.epipolar` |
| Bird's-Eye View | `extras/homography.py` | `--bev` flag in infer.py |
| Optical Flow | `extras/optical_flow.py` | `--flow` flag in infer.py |

---

## 🏷️ AHRV Dataset Classes

| ID | Class |
|----|-------|
| 0  | Traffic Cone |
| 1  | Barrier |
| 2  | Traffic Sign |
| 3  | Traffic Beacon |
| 4  | Chevron Sign |
| 5  | Road Delineator |
| 6  | Vehicle |

---

## 📄 License

AHRV Dataset: CC BY 4.0 · YOLOv8: AGPL-3.0
