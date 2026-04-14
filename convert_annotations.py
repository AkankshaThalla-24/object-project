"""
Convert Label Studio COCO export JSON export to the format used by evaluate.py.

Usage:
    python convert_annotations.py path/to/makesense_export.json

Output:
    Overwrites data/annotations/ground_truth.json
    Prints a summary of images, annotations, and categories found.
"""

import json
import os
import sys
import shutil
from pathlib import Path

# ── Ultralytics COCO class name → 0-based index mapping ───────────────────────
# makesense.ai uses the label names you typed; we map them to the same IDs
# that ultralytics uses so evaluate.py matches predictions to ground truth.
ULTRALYTICS_NAMES = {
    "person": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "airplane": 4, "bus": 5, "train": 6, "truck": 7, "boat": 8,
    "traffic light": 9, "fire hydrant": 10, "stop sign": 11,
    "parking meter": 12, "bench": 13, "bird": 14, "cat": 15,
    "dog": 16, "horse": 17, "sheep": 18, "cow": 19, "elephant": 20,
    "bear": 21, "zebra": 22, "giraffe": 23, "backpack": 24,
    "umbrella": 25, "handbag": 26, "tie": 27, "suitcase": 28,
    "frisbee": 29, "skis": 30, "snowboard": 31, "sports ball": 32,
    "kite": 33, "baseball bat": 34, "baseball glove": 35,
    "skateboard": 36, "surfboard": 37, "tennis racket": 38,
    "bottle": 39, "wine glass": 40, "cup": 41, "fork": 42,
    "knife": 43, "spoon": 44, "bowl": 45, "banana": 46, "apple": 47,
    "sandwich": 48, "orange": 49, "broccoli": 50, "carrot": 51,
    "hot dog": 52, "pizza": 53, "donut": 54, "cake": 55, "chair": 56,
    "couch": 57, "potted plant": 58, "bed": 59, "dining table": 60,
    "toilet": 61, "tv": 62, "laptop": 63, "mouse": 64, "remote": 65,
    "keyboard": 66, "cell phone": 67, "microwave": 68, "oven": 69,
    "toaster": 70, "sink": 71, "refrigerator": 72, "book": 73,
    "clock": 74, "vase": 75, "scissors": 76, "teddy bear": 77,
    "hair drier": 78, "toothbrush": 79,
}


def main():
    if len(sys.argv) < 2:
        print("Usage: python convert_annotations.py path/to/makesense_export.json")
        sys.exit(1)

    src = Path(sys.argv[1])
    if not src.exists():
        print(f"File not found: {src}")
        sys.exit(1)

    project_root = Path(__file__).parent
    gt_path = project_root / "data" / "annotations" / "ground_truth.json"
    backup_path = project_root / "data" / "annotations" / "ground_truth_auto.json"

    # ── Load makesense export ──────────────────────────────────────────────────
    with open(src) as f:
        ms = json.load(f)

    # ── Build category mapping: makesense cat ID → ultralytics cat ID ─────────
    unknown_labels = []
    cat_id_map = {}  # makesense id → ultralytics id
    categories_out = []

    for cat in ms["categories"]:
        name = cat["name"].lower().strip()
        if name in ULTRALYTICS_NAMES:
            ul_id = ULTRALYTICS_NAMES[name]
            cat_id_map[cat["id"]] = ul_id
            categories_out.append({
                "id": ul_id,
                "name": name,
                "supercategory": "object",
            })
        else:
            unknown_labels.append(cat["name"])

    if unknown_labels:
        print(f"\nWARNING: These label names were not found in COCO classes:")
        for u in unknown_labels:
            print(f"  '{u}'  — check spelling, e.g. 'car', 'truck', 'person'")
        print("  Annotations with unknown labels will be skipped.\n")

    # ── Build image mapping: makesense image id → 0-based id ──────────────────
    img_id_map = {}
    images_out = []

    for i, img in enumerate(ms["images"]):
        img_id_map[img["id"]] = i
        images_out.append({
            "id": i,
            "file_name": os.path.basename(img["file_name"]),
            "width": img["width"],
            "height": img["height"],
        })

    # ── Convert annotations ────────────────────────────────────────────────────
    annotations_out = []
    skipped = 0

    for ann in ms["annotations"]:
        ms_cat_id = ann["category_id"]
        if ms_cat_id not in cat_id_map:
            skipped += 1
            continue

        x, y, w, h = ann["bbox"]
        annotations_out.append({
            "id": len(annotations_out),
            "image_id": img_id_map[ann["image_id"]],
            "category_id": cat_id_map[ms_cat_id],
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
            "area": round(w * h, 2),
            "iscrowd": 0,
        })

    ground_truth = {
        "images": images_out,
        "annotations": annotations_out,
        "categories": sorted(categories_out, key=lambda c: c["id"]),
    }

    # ── Backup old auto-generated GT, write new ────────────────────────────────
    if gt_path.exists() and not backup_path.exists():
        shutil.copy(gt_path, backup_path)
        print(f"Backed up old ground truth → {backup_path.name}")

    with open(gt_path, "w") as f:
        json.dump(ground_truth, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    from collections import Counter
    cat_counts = Counter(a["category_id"] for a in annotations_out)
    id_to_name = {c["id"]: c["name"] for c in categories_out}

    print(f"\n{'='*55}")
    print(f"  Human annotations saved → {gt_path}")
    print(f"{'='*55}")
    print(f"  Images:      {len(images_out)}")
    print(f"  Annotations: {len(annotations_out)}" +
          (f"  ({skipped} skipped — unknown label)" if skipped else ""))
    print(f"  By class:")
    for cid, count in sorted(cat_counts.items()):
        print(f"    {id_to_name[cid]:<20} {count}")
    print(f"{'='*55}\n")
    print("Next: run the evaluation")
    print("  cd backend && source venv/bin/activate")
    print("  python ../evaluation/evaluate.py")


if __name__ == "__main__":
    main()
