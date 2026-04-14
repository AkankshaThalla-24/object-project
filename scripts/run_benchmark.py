"""
Benchmark all model variants: PyTorch, TensorRT, ONNX.
Measures latency (ms), P50, P95, and throughput (FPS).
"""

import json
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
WARMUP = 5
REPEATS = 3

MODEL_PATHS = {
    "yolov8x-pytorch":      "yolov8x.pt",
    "yolov8x-onnx":         "yolov8x.onnx",
    "yolov8x-torchscript":  "yolov8x.torchscript",
    "yolov8x-tensorrt":     "yolov8x.engine",
    "rtdetr-l-pytorch":     "rtdetr-l.pt",
    "rtdetr-l-onnx":        "rtdetr-l.onnx",
    "rtdetr-l-torchscript": "rtdetr-l.torchscript",
    "rtdetr-l-tensorrt":    "rtdetr-l.engine",
}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    images = sorted(
        os.path.join(IMAGE_DIR, f)
        for f in os.listdir(IMAGE_DIR)
        if f.endswith((".jpg", ".png"))
    )
    print(f"Found {len(images)} images for benchmarking.\n")

    if not images:
        print("No images found. Run prepare_data.py first.")
        return

    results = {}

    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            print(f"SKIP {name}: {path} not found")
            continue

        print(f"Benchmarking {name}...")
        model = YOLO(path)

        # Warmup
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(WARMUP):
            model(dummy, verbose=False)

        latencies = []
        total_dets = 0

        for img_path in images:
            img = cv2.imread(img_path)
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                res = model(img, verbose=False)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000)
            total_dets += sum(len(r.boxes) for r in res)

        avg = np.mean(latencies)
        p50 = np.percentile(latencies, 50)
        p95 = np.percentile(latencies, 95)
        fps = 1000 / avg

        results[name] = {
            "avg_ms": round(avg, 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "fps": round(fps, 2),
            "total_images": len(images),
            "total_detections": total_dets,
        }
        print(f"  Avg: {avg:.1f}ms | P50: {p50:.1f}ms | P95: {p95:.1f}ms | FPS: {fps:.1f}")

    # Save
    out = os.path.join(RESULTS_DIR, "benchmark_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    # Summary
    print(f"\n{'Model':<25} {'Avg (ms)':>10} {'P50 (ms)':>10} {'P95 (ms)':>10} {'FPS':>8}")
    print("-" * 68)
    for name, r in results.items():
        print(f"{name:<25} {r['avg_ms']:>10.1f} {r['p50_ms']:>10.1f} {r['p95_ms']:>10.1f} {r['fps']:>8.1f}")

    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
