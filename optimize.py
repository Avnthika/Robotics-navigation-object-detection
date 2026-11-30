"""
optimize.py
────────────
One-shot optimization script.

Runs the full optimization pipeline:
  1. Dynamic INT8 quantization
  2. L1 unstructured pruning (30%)
  3. Ln structured pruning (20%)
  4. ONNX + TorchScript export
  5. FPS benchmark: original vs quantized vs pruned (CPU + GPU)
  6. Model size comparison table

Run:
    python optimize.py
    python optimize.py --config config.yaml --skip-prune
"""

import argparse
import yaml
from pathlib import Path

from optimization.quantize import dynamic_quantize, export_onnx, export_torchscript, compare_model_sizes
from optimization.prune import run_pruning_pipeline
from optimization.benchmark import run_full_benchmark


def parse_args():
    p = argparse.ArgumentParser(description="Optimization pipeline")
    p.add_argument("--config",      default="config.yaml")
    p.add_argument("--weights",     default=None,  help="Override weights path")
    p.add_argument("--skip-prune",  action="store_true")
    p.add_argument("--skip-quant",  action="store_true")
    p.add_argument("--skip-bench",  action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    best_pt = args.weights or f"{cfg['train']['project']}/{cfg['train']['name']}/weights/best.pt"

    if not Path(best_pt).exists():
        print(f"[optimize] ERROR: weights not found at {best_pt}")
        print("           Run train.py first, or pass --weights <path>")
        return

    save_dir = "runs/optimized"
    amount   = cfg["optimization"]["prune_amount"]

    print("=" * 60)
    print("  Robotics Navigation — Optimization Pipeline")
    print("=" * 60)
    print(f"  Weights : {best_pt}")
    print(f"  Save to : {save_dir}")
    print("=" * 60 + "\n")

    paths = {"Original FP32": best_pt}

    # ── Quantization ──────────────────────────────────────────────────────────
    if not args.skip_quant:
        print("── Step 1: Dynamic INT8 Quantization ───────────────────────")
        int8_path = dynamic_quantize(best_pt, save_dir)
        paths["Dynamic INT8"] = int8_path

        print("\n── Step 2: ONNX Export ─────────────────────────────────────")
        onnx_path = export_onnx(best_pt, cfg["dataset"]["image_size"])
        paths["ONNX"] = onnx_path

        print("\n── Step 3: TorchScript Export ──────────────────────────────")
        ts_path = export_torchscript(best_pt, cfg["dataset"]["image_size"])
        paths["TorchScript"] = ts_path

    # ── Pruning ───────────────────────────────────────────────────────────────
    if not args.skip_prune:
        print("\n── Step 4: Unstructured Pruning (L1, 30%) ──────────────────")
        result1 = run_pruning_pipeline(best_pt, amount=amount, method="unstructured", save_dir=save_dir)
        paths["Pruned (Unstructured 30%)"] = result1["save_path"]

        print("\n── Step 5: Structured Pruning (Ln, 20%) ───────────────────")
        result2 = run_pruning_pipeline(best_pt, amount=0.2, method="structured", save_dir=save_dir)
        paths["Pruned (Structured 20%)"] = result2["save_path"]

    # ── Model size comparison ─────────────────────────────────────────────────
    print("\n── Model Size Comparison ───────────────────────────────────")
    compare_model_sizes(paths)

    # ── FPS Benchmark ─────────────────────────────────────────────────────────
    if not args.skip_bench:
        print("\n── Step 6: FPS Benchmark ───────────────────────────────────")
        run_full_benchmark(cfg)

    print("\n✅ Optimization pipeline complete!")
    print(f"   All files saved to: {save_dir}/")


if __name__ == "__main__":
    main()
