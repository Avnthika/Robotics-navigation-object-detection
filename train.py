"""
train.py
─────────
Main training script.

Steps:
  1. Load config
  2. Convert AHRV COCO → YOLO format
  3. Fine-tune YOLOv8 with transfer learning
  4. Validate and print mAP metrics

Run:
    python train.py
    python train.py --config config.yaml --model yolov8s.pt --epochs 100
"""

import argparse
import yaml
from pathlib import Path

from data.dataset import prepare_dataset
from models.detector import RoboticsDetector
from utils.metrics import MetricsLogger


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 on AHRV dataset")
    p.add_argument("--config",  default="config.yaml", help="Path to config.yaml")
    p.add_argument("--model",   default=None,          help="Override model (e.g. yolov8s.pt)")
    p.add_argument("--epochs",  default=None, type=int, help="Override epoch count")
    p.add_argument("--device",  default=None,           help="Override device (cpu/cuda/0)")
    p.add_argument("--resume",  default=None,           help="Resume from checkpoint path")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if args.model:  cfg["train"]["model"]   = args.model
    if args.epochs: cfg["train"]["epochs"]  = args.epochs
    if args.device: cfg["train"]["device"]  = args.device

    print("=" * 60)
    print("  Robotics Navigation — Object Detection Training")
    print("=" * 60)
    print(f"  Model   : {cfg['train']['model']}")
    print(f"  Epochs  : {cfg['train']['epochs']}")
    print(f"  Device  : {cfg['train']['device'] or 'auto'}")
    print(f"  Dataset : {cfg['dataset']['root']}")
    print("=" * 60 + "\n")

    # ── Step 1: Prepare dataset ──────────────────────────────────────────────
    print("── Step 1: Preparing AHRV dataset (COCO → YOLO) ───────────────")
    data_yaml = prepare_dataset(cfg)
    print(f"   data.yaml → {data_yaml}\n")

    # ── Step 2: Fine-tune model ──────────────────────────────────────────────
    print("── Step 2: Transfer learning fine-tune ─────────────────────────")
    detector = RoboticsDetector(cfg)

    if args.resume:
        detector.load_weights(args.resume)
    else:
        detector.load_pretrained()

    results = detector.train(data_yaml)
    print(f"\n   Training complete. Best weights → {detector.best_weights}")

    # ── Step 3: Validate ─────────────────────────────────────────────────────
    print("\n── Step 3: Validation ──────────────────────────────────────────")
    detector.load_weights(detector.best_weights)
    metrics = detector.validate(data_yaml)

    logger = MetricsLogger()
    logger.log_map(
        label="YOLOv8 Fine-tuned (AHRV)",
        map50=float(metrics.box.map50),
        map50_95=float(metrics.box.map),
    )
    logger.save("training_metrics.json")

    print("\n✅ Training pipeline complete!")
    print(f"   Best weights saved at: {detector.best_weights}")


if __name__ == "__main__":
    main()
