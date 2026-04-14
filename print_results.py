"""
Print a combined summary of all benchmark and mAP results.

Usage:
    cd objdet-project
    python print_results.py
"""

import json
import os

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def load(fname):
    path = os.path.join(RESULTS, fname)
    with open(path) as f:
        return json.load(f)


def main():
    bench_gpu  = load("benchmark_results_gpu.json")
    bench_cpu  = load("benchmark_results.json")
    map_gpu    = load("mAP_results_gpu.json")

    # ── GPU Benchmark ─────────────────────────────────────────────────────────
    print()
    print("=" * 75)
    print("  GPU BENCHMARK  (NVIDIA A100 · CUDA 12.8)")
    print("  Acceleration methods: ONNX-CUDA  |  TensorRT FP16")
    print("=" * 75)
    print(f"{'Model':<28} {'Backend':<18} {'Avg (ms)':>9} {'P50 (ms)':>9} {'P95 (ms)':>9} {'FPS':>7}")
    print("-" * 75)

    backend_map = {
        "yolov8x-pytorch":        ("YOLOv8x",   "PyTorch"),
        "yolov8x-onnx-cuda":      ("YOLOv8x",   "ONNX-CUDA"),
        "yolov8x-tensorrt-fp16":  ("YOLOv8x",   "TensorRT FP16"),
        "rtdetr-l-pytorch":       ("RT-DETR-l", "PyTorch"),
        "rtdetr-l-onnx-cuda":     ("RT-DETR-l", "ONNX-CUDA"),
        "rtdetr-l-tensorrt-fp16": ("RT-DETR-l", "TensorRT FP16"),
    }

    for key, r in bench_gpu.items():
        model, backend = backend_map.get(key, (key, ""))
        speedup = ""
        # Compute speedup vs PyTorch baseline
        base_key = "yolov8x-pytorch" if "yolov8x" in key else "rtdetr-l-pytorch"
        if key != base_key and base_key in bench_gpu:
            ratio = bench_gpu[base_key]["avg_ms"] / r["avg_ms"]
            speedup = f"  ({ratio:.1f}x)"
        print(f"  {model:<12} {backend:<18} {r['avg_ms']:>9.1f} {r['p50_ms']:>9.1f} "
              f"{r['p95_ms']:>9.1f} {r['fps']:>7.1f}{speedup}")

    # ── mAP Results ───────────────────────────────────────────────────────────
    print()
    print("=" * 75)
    print("  ACCURACY  (COCO mAP · Human-annotated ground truth · 13 frames)")
    print("=" * 75)
    print(f"{'Model':<28} {'Backend':<18} {'mAP@.5:.95':>11} {'mAP@.5':>8} {'mAP@.75':>8}")
    print("-" * 75)

    for key, r in map_gpu.items():
        model, backend = backend_map.get(key, (key, ""))
        if "note" in r:
            print(f"  {model:<12} {backend:<18} {'N/A':>11}")
        else:
            print(f"  {model:<12} {backend:<18} {r['mAP_50_95']:>11.4f} "
                  f"{r['mAP_50']:>8.4f} {r['mAP_75']:>8.4f}")

    # ── Local CPU Benchmark (for comparison) ──────────────────────────────────
    print()
    print("=" * 75)
    print("  LOCAL CPU BENCHMARK  (Apple M2 · no GPU acceleration)")
    print("=" * 75)
    print(f"{'Model':<28} {'Backend':<18} {'Avg (ms)':>9} {'FPS':>7}")
    print("-" * 75)

    cpu_map = {
        "yolov8x-pytorch":    ("YOLOv8x",   "PyTorch"),
        "yolov8x-onnx":       ("YOLOv8x",   "ONNX (CPU)"),
        "yolov8x-torchscript":("YOLOv8x",   "TorchScript"),
        "rtdetr-l-pytorch":   ("RT-DETR-l", "PyTorch"),
        "rtdetr-l-onnx":      ("RT-DETR-l", "ONNX (CPU)"),
        "rtdetr-l-torchscript":("RT-DETR-l","TorchScript"),
    }

    for key, r in bench_cpu.items():
        model, backend = cpu_map.get(key, (key, ""))
        print(f"  {model:<12} {backend:<18} {r['avg_ms']:>9.1f} {r['fps']:>7.1f}")

    # ── Key Takeaways ─────────────────────────────────────────────────────────
    yolo_base = bench_gpu.get("yolov8x-pytorch", {}).get("avg_ms", 1)
    yolo_trt  = bench_gpu.get("yolov8x-tensorrt-fp16", {}).get("avg_ms", 1)
    rtdetr_base = bench_gpu.get("rtdetr-l-pytorch", {}).get("avg_ms", 1)
    rtdetr_trt  = bench_gpu.get("rtdetr-l-tensorrt-fp16", {}).get("avg_ms", 1)

    print()
    print("=" * 75)
    print("  KEY TAKEAWAYS")
    print("=" * 75)
    print(f"  YOLOv8x   PyTorch → TensorRT FP16:  {yolo_base:.1f}ms → {yolo_trt:.1f}ms  "
          f"({yolo_base/yolo_trt:.1f}x speedup)")
    print(f"  RT-DETR-l PyTorch → TensorRT FP16:  {rtdetr_base:.1f}ms → {rtdetr_trt:.1f}ms  "
          f"({rtdetr_base/rtdetr_trt:.1f}x speedup)")
    print(f"  YOLOv8x   PyTorch → ONNX-CUDA:      {yolo_base:.1f}ms → "
          f"{bench_gpu.get('yolov8x-onnx-cuda',{}).get('avg_ms',0):.1f}ms")
    print(f"  YOLOv8x   mAP@.5:  {map_gpu.get('yolov8x-pytorch',{}).get('mAP_50', 0):.4f}")
    print(f"  RT-DETR-l mAP@.5:  {map_gpu.get('rtdetr-l-pytorch',{}).get('mAP_50', 0):.4f}")
    print()


if __name__ == "__main__":
    main()
