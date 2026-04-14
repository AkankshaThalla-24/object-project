"""
COCO-style mAP evaluation across all model variants.
Compares detection accuracy to verify acceleration preserves quality.
"""

import json
import os

import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

GT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "annotations", "ground_truth.json")
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CONF_THRESH = 0.001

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

    if not os.path.exists(GT_PATH):
        print(f"Ground truth not found: {GT_PATH}")
        print("Run prepare_data.py first, then review annotations.")
        return

    coco_gt = COCO(GT_PATH)
    image_ids = coco_gt.getImgIds()
    print(f"Ground truth: {len(image_ids)} images\n")

    all_results = {}

    for model_name, model_path in MODEL_PATHS.items():
        if not os.path.exists(model_path):
            print(f"SKIP {model_name}: file not found")
            continue

        print(f"Evaluating {model_name}...")
        model = YOLO(model_path)
        num_classes = len(model.names)
        # RT-DETR in ultralytics 8.2.x has two bugs with non-square images:
        # (1) xyxy coordinates come out normalized [0,1] instead of pixel space,
        # (2) box.cls returns values beyond num_classes.
        # Fix: let ultralytics handle its own letterbox preprocessing (preserves
        # aspect ratio), then only apply the normalization fix when needed.
        is_rtdetr = "rtdetr" in model_name.lower()
        coco_results = []

        for img_info in coco_gt.loadImgs(image_ids):
            img_path = os.path.join(IMAGE_DIR, img_info["file_name"])
            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]

            raw_boxes = model(img, conf=CONF_THRESH, verbose=False, imgsz=640)
            oob_count = 0
            for r in raw_boxes:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id >= num_classes:
                        oob_count += 1
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # RT-DETR bug: coordinates come out normalized [0,1]
                    # instead of pixel space for non-square images.
                    if is_rtdetr and max(x1, y1, x2, y2) < 2.0:
                        x1, y1 = x1 * orig_w, y1 * orig_h
                        x2, y2 = x2 * orig_w, y2 * orig_h

                    # Skip degenerate zero-width/height boxes
                    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                        continue

                    coco_results.append({
                        "image_id": img_info["id"],
                        "category_id": cls_id,
                        "bbox": [round(x1, 2), round(y1, 2),
                                 round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(box.conf[0]), 4),
                    })

        pred_path = os.path.join(RESULTS_DIR, f"{model_name}_predictions.json")
        with open(pred_path, "w") as f:
            json.dump(coco_results, f)

        if not coco_results:
            if is_rtdetr and model_name != "rtdetr-l-pytorch":
                msg = ("RT-DETR ONNX/TorchScript postprocessing incompatible on CPU "
                       "(out-of-range class IDs / degenerate coordinates). "
                       "Use .pt for mAP evaluation.")
                print(f"  N/A — {msg}")
                all_results[model_name] = {"note": msg}
            else:
                print("  No detections!")
            continue

        coco_dt = coco_gt.loadRes(pred_path)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        all_results[model_name] = {
            "mAP_50_95": round(coco_eval.stats[0], 4),
            "mAP_50": round(coco_eval.stats[1], 4),
            "mAP_75": round(coco_eval.stats[2], 4),
            "mAP_small": round(coco_eval.stats[3], 4),
            "mAP_medium": round(coco_eval.stats[4], 4),
            "mAP_large": round(coco_eval.stats[5], 4),
        }
        print()

    # Save
    out = os.path.join(RESULTS_DIR, "mAP_results.json")
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    print(f"\n{'='*75}")
    print(f"{'Model':<28} {'mAP@.5:.95':>12} {'mAP@.5':>10} {'mAP@.75':>10}  Note")
    print("-" * 75)
    for name, r in all_results.items():
        if "note" in r and "mAP_50_95" not in r:
            print(f"{name:<28} {'N/A':>12} {'N/A':>10} {'N/A':>10}  {r['note']}")
        else:
            print(f"{name:<28} {r['mAP_50_95']:>12.4f} {r['mAP_50']:>10.4f} {r['mAP_75']:>10.4f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
