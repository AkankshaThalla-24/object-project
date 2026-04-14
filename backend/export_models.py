"""
Download pretrained models and export to ONNX + TensorRT.
Run this once before starting the backend.
"""

import gc
import os
import torch
from ultralytics import YOLO


def main():
    print("=" * 60)
    print("Model Download & Export")
    print("=" * 60)

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print()

    # --- Download pretrained models ---
    print("[1/6] Downloading YOLOv8x...")
    yolo = YOLO("yolov8x.pt")

    print("[2/6] Downloading RT-DETR-l...")
    rtdetr = YOLO("rtdetr-l.pt")

    # --- Export ONNX ---
    print("\n[3/6] Exporting YOLOv8x -> ONNX...")
    yolo.export(format="onnx", opset=12, simplify=True)
    print("  Done!")

    print("[4/6] Exporting RT-DETR-l -> ONNX...")
    rtdetr.export(format="onnx", opset=12, simplify=True)
    print("  Done!")

    # --- Export TorchScript (works on all platforms, no GPU required) ---
    print("\n[5/6] Exporting YOLOv8x -> TorchScript...")
    yolo.export(format="torchscript")
    print("  Done!")

    print("[6/6] Exporting RT-DETR-l -> TorchScript...")
    rtdetr.export(format="torchscript")
    print("  Done!")

    # --- Export TensorRT (GPU only) ---
    if torch.cuda.is_available():
        del yolo, rtdetr
        gc.collect()
        torch.cuda.empty_cache()

        print("\n[Bonus] Exporting YOLOv8x -> TensorRT (FP16)...")
        m = YOLO("yolov8x.pt")
        m.export(format="engine", half=True, device=0)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print("  Done!")

        print("[Bonus] Exporting RT-DETR-l -> TensorRT (FP16)...")
        m = YOLO("rtdetr-l.pt")
        m.export(format="engine", half=True, device=0)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print("  Done!")
    else:
        print("\n[Bonus] SKIP TensorRT (no GPU — TorchScript used instead)")

    # --- Verify ---
    print("\n" + "=" * 60)
    print("Exported Models:")
    for f in ["yolov8x.pt", "yolov8x.onnx", "yolov8x.torchscript",
              "rtdetr-l.pt", "rtdetr-l.onnx", "rtdetr-l.torchscript",
              "yolov8x.engine", "rtdetr-l.engine"]:
        if os.path.exists(f):
            size = os.path.getsize(f) / 1024 / 1024
            print(f"  ✅ {f} ({size:.1f} MB)")
        else:
            status = "GPU only — skipped" if f.endswith(".engine") else "NOT FOUND"
            print(f"  ❌ {f} ({status})")
    print("=" * 60)


if __name__ == "__main__":
    main()
