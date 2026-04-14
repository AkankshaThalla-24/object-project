"""
Prepare your data:
1. Extract frames from video(s) in data/videos/
2. Generate pseudo ground-truth annotations using YOLOv8x
3. Save COCO-format JSON to data/annotations/

After running this, review annotations in Label Studio or CVAT.
"""

import cv2
import json
import os
from ultralytics import YOLO


VIDEO_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "videos")
FRAME_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")
ANNOT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "annotations")
FRAME_INTERVAL = 30  # Extract every 30th frame (~1 fps for 30fps video)


def extract_frames():
    """Extract frames from all videos in data/videos/."""
    os.makedirs(FRAME_DIR, exist_ok=True)

    extensions = (".mp4", ".avi", ".mov", ".mkv", ".MOV", ".MP4")
    video_files = [f for f in os.listdir(VIDEO_DIR) if f.endswith(extensions)]

    if not video_files:
        print(f"No videos found in {VIDEO_DIR}/")
        print("Put your video file there and run again.")
        return 0

    print(f"Found {len(video_files)} video(s)")
    total = 0

    for vf in video_files:
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, vf))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\n  {vf}: {fps:.0f} FPS, {count} frames, {count/fps:.1f}s")

        idx = 0
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % FRAME_INTERVAL == 0:
                fname = f"{os.path.splitext(vf)[0]}_frame_{idx:06d}.jpg"
                cv2.imwrite(os.path.join(FRAME_DIR, fname), frame)
                saved += 1
            idx += 1
        cap.release()
        total += saved
        print(f"  Extracted {saved} frames")

    print(f"\nTotal: {total} frames saved to {FRAME_DIR}/")
    return total


def generate_pseudo_gt():
    """Run YOLOv8x on extracted frames to generate COCO annotations."""
    os.makedirs(ANNOT_DIR, exist_ok=True)

    images = sorted([f for f in os.listdir(FRAME_DIR) if f.endswith((".jpg", ".png"))])
    if not images:
        print("No frames found. Run extract_frames() first.")
        return

    print(f"\nGenerating pseudo ground-truth for {len(images)} frames...")
    model = YOLO("yolov8x.pt")

    coco = {"images": [], "annotations": [], "categories": []}

    for cat_id, cat_name in model.names.items():
        coco["categories"].append({
            "id": cat_id,
            "name": cat_name,
            "supercategory": "object"
        })

    ann_id = 0
    for img_id, img_name in enumerate(images):
        img_path = os.path.join(FRAME_DIR, img_name)
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        coco["images"].append({
            "id": img_id,
            "file_name": img_name,
            "width": w,
            "height": h
        })

        results = model(img_path, conf=0.5, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bw, bh = x2 - x1, y2 - y1
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(box.cls[0]),
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0
                })
                ann_id += 1

    gt_path = os.path.join(ANNOT_DIR, "ground_truth.json")
    with open(gt_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"\nPseudo ground-truth generated:")
    print(f"  Images: {len(coco['images'])}")
    print(f"  Annotations: {len(coco['annotations'])}")
    print(f"  Saved to: {gt_path}")
    print()
    print("⚠️  IMPORTANT: Review and correct these annotations!")
    print("  1. Go to https://app.heartex.com (Label Studio) or https://app.cvat.ai")
    print("  2. Upload frames from data/images/")
    print("  3. Import this JSON to pre-fill boxes")
    print("  4. Fix errors, delete wrong boxes, add missed objects")
    print("  5. Export as COCO JSON -> save to data/annotations/ground_truth.json")


if __name__ == "__main__":
    n = extract_frames()
    if n > 0:
        generate_pseudo_gt()
