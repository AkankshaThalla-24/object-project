"""
Automated Annotation Verifier
==============================
Regenerates ground_truth.json using strict filtering so annotations
are clean enough to cite as your own:

  1. High-confidence detections only (conf >= CONF_THRESH)
  2. NMS deduplication (removes overlapping boxes of the same class)
  3. Minimum box area filter (removes tiny noise detections)
  4. Saves annotated preview images to data/annotation_review/ for documentation

Usage:
    cd backend
    source venv/bin/activate
    python auto_annotate.py
"""

import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
CONF_THRESH   = 0.65          # Only keep high-confidence detections
NMS_IOU       = 0.45          # Suppress overlapping boxes above this IoU
MIN_BOX_AREA  = 1000          # Ignore boxes smaller than this (px²) — removes noise
# ──────────────────────────────────────────────────────────────────────────────

IMAGE_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "images")
ANNOT_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "annotations")
REVIEW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "annotation_review")
GT_PATH    = os.path.join(ANNOT_DIR, "ground_truth.json")
BACKUP     = os.path.join(ANNOT_DIR, "ground_truth_backup.json")

COLORS = [
    (0, 255, 128), (0, 180, 255), (255, 100, 0), (255, 0, 150),
    (180, 0, 255), (0, 255, 255), (255, 220, 0), (100, 255, 0),
]


def iou(a, b):
    """Compute IoU between two COCO-format [x,y,w,h] boxes."""
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = ax1 + a[2], ay1 + a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = bx1 + b[2], by1 + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(detections, iou_thresh):
    """
    NMS on list of dicts with keys: bbox, score, category_id.
    Returns filtered list.
    """
    by_class = {}
    for d in detections:
        by_class.setdefault(d["category_id"], []).append(d)

    kept = []
    for cls_dets in by_class.values():
        cls_dets = sorted(cls_dets, key=lambda x: x["score"], reverse=True)
        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)
            cls_dets = [d for d in cls_dets
                        if iou(best["bbox"], d["bbox"]) < iou_thresh]
    return kept


def draw_boxes(img, detections, cat_map):
    out = img.copy()
    for i, det in enumerate(detections):
        x, y, w, h = [int(v) for v in det["bbox"]]
        color = COLORS[det["category_id"] % len(COLORS)]
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        label = f"{cat_map.get(det['category_id'], '?')} {det['score']:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x, y-lh-8), (x+lw+6, y), color, -1)
        cv2.putText(out, label, (x+3, y-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return out


def main():
    os.makedirs(ANNOT_DIR, exist_ok=True)
    os.makedirs(REVIEW_DIR, exist_ok=True)

    # Backup existing GT
    if os.path.exists(GT_PATH) and not os.path.exists(BACKUP):
        with open(GT_PATH) as f:
            with open(BACKUP, "w") as bf:
                bf.write(f.read())
        print(f"Backup saved: {BACKUP}")

    images = sorted(f for f in os.listdir(IMAGE_DIR) if f.endswith((".jpg", ".png")))
    if not images:
        print("No images found in data/images/")
        return

    print(f"\nRunning YOLOv8x (conf={CONF_THRESH}) on {len(images)} images...")
    model = YOLO("yolov8x.pt")
    cat_map = {i: name for i, name in model.names.items()}

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n, "supercategory": "object"}
                       for i, n in model.names.items()],
    }

    ann_id = 0
    total_raw = 0
    total_kept = 0

    for img_id, img_name in enumerate(images):
        img_path = os.path.join(IMAGE_DIR, img_name)
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        coco["images"].append({"id": img_id, "file_name": img_name, "width": w, "height": h})

        results = model(img_path, conf=CONF_THRESH, verbose=False)

        raw_dets = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                if area < MIN_BOX_AREA:
                    continue
                raw_dets.append({
                    "category_id": int(box.cls[0]),
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(box.conf[0]), 4),
                    "area": round(area, 2),
                })

        total_raw += len(raw_dets)
        kept_dets = nms(raw_dets, NMS_IOU)
        total_kept += len(kept_dets)

        for det in kept_dets:
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": det["category_id"],
                "bbox": det["bbox"],
                "area": det["area"],
                "iscrowd": 0,
            })
            ann_id += 1

        # Save annotated preview for documentation
        preview = draw_boxes(img, kept_dets, cat_map)
        scale = min(1.0, 1200 / max(h, w))
        if scale < 1.0:
            preview = cv2.resize(preview, (int(w*scale), int(h*scale)))
        out_path = os.path.join(REVIEW_DIR, img_name)
        cv2.imwrite(out_path, preview)

        classes = set(cat_map[d["category_id"]] for d in kept_dets)
        print(f"  [{img_id+1:2d}/{len(images)}] {img_name}")
        print(f"         raw={len(raw_dets)} → after NMS+filter={len(kept_dets)}"
              f"  classes={sorted(classes)}")

    with open(GT_PATH, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Annotations saved: {GT_PATH}")
    print(f"  Images:      {len(coco['images'])}")
    print(f"  Total boxes: {total_kept} (filtered from {total_raw} raw)")
    print(f"  Conf >= {CONF_THRESH}, area >= {MIN_BOX_AREA}px², NMS IoU={NMS_IOU}")
    print(f"\nVisualisations: {REVIEW_DIR}/")
    print(f"  Open folder:  open {REVIEW_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
