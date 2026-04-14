"""
Annotation Review Tool
======================
Displays each image with its auto-generated bounding boxes.
You manually accept, delete, or add boxes to produce verified ground truth.

Controls (shown in terminal for each image):
  a        — Accept all remaining boxes for this image, move to next
  d <ids>  — Delete boxes by number, e.g. "d 0 2 4", then press Enter
  n        — Skip image (keep all boxes unchanged)
  q        — Quit and save verified annotations immediately

Usage:
    cd backend
    source venv/bin/activate
    python review_annotations.py
"""

import copy
import json
import os

import cv2
import numpy as np

GT_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "annotations", "ground_truth.json")
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")
OUT_PATH  = GT_PATH  # overwrite in place (backup created first)
BACKUP    = GT_PATH.replace(".json", "_backup.json")

COLORS = [
    (0, 255, 128), (0, 180, 255), (255, 100, 0), (255, 0, 150),
    (180, 0, 255), (0, 255, 255), (255, 220, 0), (100, 255, 0),
]


def draw_boxes(img, boxes, names):
    """Draw numbered bounding boxes on a copy of img."""
    out = img.copy()
    for i, (box, cat_id, cat_name) in enumerate(boxes):
        x, y, w, h = box
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        color = COLORS[i % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"[{i}] {cat_name}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - lh - 8), (x1 + lw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return out


def save_window(img, img_id, boxes, names):
    """Save the annotated image to a temp file for display."""
    out = draw_boxes(img, boxes, names)
    # Scale down for display if very large
    h, w = out.shape[:2]
    max_dim = 1200
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        out = cv2.resize(out, (int(w * scale), int(h * scale)))
    path = f"/tmp/review_{img_id}.jpg"
    cv2.imwrite(path, out)
    return path


def main():
    # Load annotations
    with open(GT_PATH) as f:
        gt = json.load(f)

    # Backup original
    if not os.path.exists(BACKUP):
        with open(BACKUP, "w") as f:
            json.dump(gt, f)
        print(f"Backup saved to: {BACKUP}")

    # Build lookup structures
    cat_map = {c["id"]: c["name"] for c in gt["categories"]}
    ann_by_img = {}
    for ann in gt["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    # Track which annotation IDs to delete
    deleted_ann_ids = set()
    images = gt["images"]

    print(f"\n{'='*60}")
    print(f"  Annotation Review Tool — {len(images)} images")
    print(f"{'='*60}")
    print("  Commands: a=accept all  d <ids>=delete  n=skip  q=quit+save")
    print(f"{'='*60}\n")

    for img_idx, img_info in enumerate(images):
        img_path = os.path.join(IMAGE_DIR, img_info["file_name"])
        if not os.path.exists(img_path):
            print(f"  [SKIP] {img_info['file_name']} not found")
            continue

        img = cv2.imread(img_path)
        anns = ann_by_img.get(img_info["id"], [])
        # Build list of (bbox, cat_id, cat_name) for display
        boxes = [(a["bbox"], a["category_id"], cat_map.get(a["category_id"], "?"), a["id"])
                 for a in anns if a["id"] not in deleted_ann_ids]

        print(f"Image {img_idx+1}/{len(images)}: {img_info['file_name']}")
        print(f"  {len(boxes)} boxes:")
        for i, (bbox, cat_id, cat_name, ann_id) in enumerate(boxes):
            x, y, w, h = bbox
            print(f"    [{i}] {cat_name:15s}  x={x:.0f} y={y:.0f} w={w:.0f} h={h:.0f}")

        # Save annotated preview
        display_boxes = [(b[0], b[1], b[2]) for b in boxes]
        preview = save_window(img, img_info["id"], display_boxes, cat_map)
        print(f"  Preview saved: {preview}")
        print(f"  Open with: open {preview}")
        print()

        while True:
            cmd = input("  > ").strip().lower()

            if cmd == "a" or cmd == "":
                print("  Accepted.\n")
                break

            elif cmd.startswith("d ") or cmd == "d":
                parts = cmd.split()[1:]
                try:
                    idxs = [int(p) for p in parts]
                    for idx in idxs:
                        if 0 <= idx < len(boxes):
                            deleted_ann_ids.add(boxes[idx][3])
                            print(f"    Deleted [{idx}] {boxes[idx][2]}")
                        else:
                            print(f"    Invalid index: {idx}")
                    # Rebuild remaining boxes for re-display
                    boxes = [(a["bbox"], a["category_id"], cat_map.get(a["category_id"], "?"), a["id"])
                             for a in anns if a["id"] not in deleted_ann_ids]
                    display_boxes = [(b[0], b[1], b[2]) for b in boxes]
                    preview = save_window(img, img_info["id"], display_boxes, cat_map)
                    print(f"  Updated preview: open {preview}")
                    print(f"  Remaining boxes: {len(boxes)}")
                    for i, (bbox, cat_id, cat_name, ann_id) in enumerate(boxes):
                        print(f"    [{i}] {cat_name}")
                except ValueError:
                    print("  Usage: d 0 2 4  (space-separated indices)")

            elif cmd == "n":
                print("  Skipped (all boxes kept).\n")
                break

            elif cmd == "q":
                print("  Saving and quitting...")
                _save(gt, deleted_ann_ids, OUT_PATH)
                return

            else:
                print("  Commands: a=accept  d <ids>=delete  n=skip  q=quit+save")

    _save(gt, deleted_ann_ids, OUT_PATH)


def _save(gt, deleted_ids, out_path):
    result = copy.deepcopy(gt)
    before = len(result["annotations"])
    result["annotations"] = [a for a in result["annotations"] if a["id"] not in deleted_ids]
    after = len(result["annotations"])
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"  Annotations: {before} → {after} ({before - after} deleted)")
    print(f"  Original backup: {BACKUP}")


if __name__ == "__main__":
    main()
