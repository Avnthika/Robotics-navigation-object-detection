"""
infer.py
─────────
Inference script: detect objects + estimate distances + annotate results.

Supports:
  - Single image
  - Directory of images
  - Video file
  - Webcam (device index)

Run:
    python infer.py --source path/to/image.jpg
    python infer.py --source path/to/video.mp4 --show
    python infer.py --source 0                          # webcam
    python infer.py --source data/ahrv_dataset_v100/test/images --save
    python infer.py --bev          # enable bird's-eye view
    python infer.py --flow         # enable optical flow tracking
"""

import argparse
import time
import cv2
import yaml
import numpy as np
from pathlib import Path

from models.detector import RoboticsDetector
from distance.estimator import DistanceEstimator
from utils.visualize import draw_detections, draw_fps, save_annotated, make_comparison_grid
from extras.homography import apply_bev_pipeline, compute_bev_homography, \
    default_src_points, default_dst_points
from extras.optical_flow import SparseTracker, draw_tracks


def parse_args():
    p = argparse.ArgumentParser(description="Inference + Distance Estimation")
    p.add_argument("--config",   default="config.yaml")
    p.add_argument("--weights",  default=None,          help="Path to model weights (.pt)")
    p.add_argument("--source",   default=None,          help="Image / video / dir / webcam index")
    p.add_argument("--conf",     default=0.25, type=float)
    p.add_argument("--iou",      default=0.45, type=float)
    p.add_argument("--show",     action="store_true",   help="Display frames with cv2.imshow")
    p.add_argument("--save",     action="store_true",   help="Save annotated output")
    p.add_argument("--bev",      action="store_true",   help="Show bird's-eye view")
    p.add_argument("--flow",     action="store_true",   help="Enable optical flow tracking")
    p.add_argument("--out",      default=None,          help="Output directory")
    return p.parse_args()


def detections_from_result(result, class_names: list[str]) -> list[dict]:
    """Convert Ultralytics result to list of detection dicts."""
    dets = []
    if result.boxes is None:
        return dets
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append({
            "bbox":     (x1, y1, x2, y2),
            "class_id": int(box.cls[0].item()),
            "conf":     float(box.conf[0].item()),
        })
    return dets


def process_frame(
    frame: np.ndarray,
    detector: RoboticsDetector,
    estimator: DistanceEstimator,
    cfg: dict,
    conf: float,
    iou: float,
    tracker: SparseTracker | None = None,
    H_bev: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict], np.ndarray | None]:
    """
    Run full pipeline on a single frame.

    Returns:
        (annotated_frame, detections, bev_frame or None)
    """
    class_names = cfg["dataset"]["classes"]

    # Detection
    results = list(detector.predict(frame, conf=conf, iou=iou))
    if not results:
        return frame, [], None

    result = results[0]
    dets = detections_from_result(result, class_names)

    # Distance estimation
    estimator.estimate_batch(dets)

    # Draw annotations
    annotated = frame.copy()
    draw_detections(annotated, dets, class_names)

    # Optical flow
    if tracker is not None:
        tracks = tracker.update(frame)
        annotated = draw_tracks(annotated, tracks)

    # Bird's-eye view
    bev_frame = None
    if H_bev is not None:
        _, bev_frame = apply_bev_pipeline(frame, dets, class_names, H_bev)

    return annotated, dets, bev_frame


def run_on_image(frame: np.ndarray, args, detector, estimator, cfg):
    """Process a single image."""
    annotated, dets, bev = process_frame(
        frame, detector, estimator, cfg,
        args.conf, args.iou,
        H_bev=_make_H(frame, args),
    )

    # Print results
    print(f"\nDetected {len(dets)} objects:")
    for d in dets:
        print(f"  {d['label']:40s}  bearing: {estimator.bearing_angle(d['bbox']):+.1f}°")

    if args.show:
        comparison = make_comparison_grid(frame, annotated)
        cv2.imshow("Before vs After", comparison)
        if bev is not None:
            cv2.imshow("Bird's Eye View", bev)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if args.save:
        out_dir = args.out or "runs/infer"
        save_annotated(annotated, f"{out_dir}/annotated.jpg")
        comparison = make_comparison_grid(frame, annotated)
        save_annotated(comparison, f"{out_dir}/comparison.jpg")
        if bev is not None:
            save_annotated(bev, f"{out_dir}/bev.jpg")

    return dets


def run_on_video(source, args, detector, estimator, cfg):
    """Process a video file or webcam stream."""
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    fps_cap = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_writer = None
    if args.save:
        out_dir = Path(args.out or "runs/infer")
        out_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(str(out_dir / "output.mp4"), fourcc, fps_cap, (w, h))

    tracker = SparseTracker() if args.flow else None
    H_bev   = _make_H_wh(w, h, args)

    first_frame = True
    frame_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        annotated, dets, bev = process_frame(
            frame, detector, estimator, cfg,
            args.conf, args.iou,
            tracker=tracker,
            H_bev=H_bev,
        )

        # Init tracker on first frame with detections
        if first_frame and tracker is not None and dets:
            tracker.init(frame, dets)
            first_frame = False

        t1 = time.perf_counter()
        fps = 1.0 / (t1 - t0 + 1e-9)
        frame_times.append(t1 - t0)

        draw_fps(annotated, fps)

        if out_writer:
            out_writer.write(annotated)

        if args.show:
            cv2.imshow("Robotics Nav — Detections", annotated)
            if bev is not None:
                cv2.imshow("Bird's Eye View", bev)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()

    avg_fps = 1.0 / (sum(frame_times) / max(len(frame_times), 1) + 1e-9)
    print(f"\n[infer] Video done. Average FPS: {avg_fps:.1f}")


def _make_H(frame: np.ndarray, args) -> np.ndarray | None:
    if not args.bev:
        return None
    h, w = frame.shape[:2]
    return _make_H_wh(w, h, args)


def _make_H_wh(w: int, h: int, args) -> np.ndarray | None:
    if not args.bev:
        return None
    src = default_src_points(w, h)
    dst = default_dst_points(640, 640)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC)
    return H


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Weights: CLI > config best.pt
    weights = args.weights or f"{cfg['train']['project']}/{cfg['train']['name']}/weights/best.pt"
    if not Path(weights).exists():
        # Try pretrained if fine-tuned doesn't exist yet
        weights = cfg["train"]["model"]
        print(f"[infer] Fine-tuned weights not found — using pretrained: {weights}")

    source = args.source or cfg["infer"]["source"]
    if source is None:
        raise ValueError("Provide --source (image path / video / webcam index)")

    print("=" * 60)
    print("  Robotics Navigation — Inference + Distance Estimation")
    print("=" * 60)
    print(f"  Weights : {weights}")
    print(f"  Source  : {source}")
    print(f"  Conf    : {args.conf}   IoU: {args.iou}")
    print(f"  BEV     : {args.bev}   Flow: {args.flow}")
    print("=" * 60 + "\n")

    # Init modules
    detector  = RoboticsDetector(cfg)
    detector.load_weights(weights)
    estimator = DistanceEstimator(cfg)

    source_path = Path(str(source))

    # ── Route to correct handler ──────────────────────────────────────────────
    if str(source).isdigit():
        # Webcam
        run_on_video(source, args, detector, estimator, cfg)

    elif source_path.is_file():
        suffix = source_path.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            frame = cv2.imread(str(source_path))
            run_on_image(frame, args, detector, estimator, cfg)
        else:
            # Video file
            run_on_video(str(source_path), args, detector, estimator, cfg)

    elif source_path.is_dir():
        # Batch over all images in directory
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [p for p in source_path.iterdir() if p.suffix.lower() in exts]
        print(f"[infer] Found {len(images)} images in {source_path}")
        out_dir = args.out or "runs/infer"
        for img_path in sorted(images):
            frame = cv2.imread(str(img_path))
            dets  = run_on_image(frame, args, detector, estimator, cfg)

    print("\n✅ Inference complete.")


if __name__ == "__main__":
    main()
