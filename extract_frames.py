"""
Extract frames from video for annotation.

Usage:
    python extract_frames.py                  # uses defaults below
    python extract_frames.py --interval 60    # every 60 frames
    python extract_frames.py --max 30         # cap at 30 frames

Output: data/images/
"""

import argparse
import os
import cv2

VIDEO_DIR  = os.path.join(os.path.dirname(__file__), "data", "videos")
FRAME_DIR  = os.path.join(os.path.dirname(__file__), "data", "images")

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INTERVAL = 30   # save every Nth frame  (30fps video → 1 frame/sec)
DEFAULT_MAX      = 30   # max frames to extract (enough for solid mAP eval)
# ──────────────────────────────────────────────────────────────────────────────


def extract(interval: int, max_frames: int):
    os.makedirs(FRAME_DIR, exist_ok=True)

    extensions = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".MOV")
    videos = [f for f in os.listdir(VIDEO_DIR) if f.endswith(extensions)]

    if not videos:
        print(f"No video found in {VIDEO_DIR}/")
        return

    for vfile in videos:
        vpath = os.path.join(VIDEO_DIR, vfile)
        cap   = cv2.VideoCapture(vpath)
        fps   = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stem  = os.path.splitext(vfile)[0]

        print(f"\nVideo : {vfile}")
        print(f"  FPS   : {fps:.1f}")
        print(f"  Frames: {total}  ({total/fps:.1f}s)")
        print(f"  Saving every {interval} frames, max {max_frames}")
        print()

        frame_idx = 0
        saved     = 0

        while saved < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % interval == 0:
                fname = f"{stem}_frame_{frame_idx:06d}.jpg"
                fpath = os.path.join(FRAME_DIR, fname)
                cv2.imwrite(fpath, frame)
                saved += 1
                ts = frame_idx / fps if fps > 0 else 0
                print(f"  [{saved:3d}] frame {frame_idx:6d}  ({ts:6.1f}s)  → {fname}")

            frame_idx += 1

        cap.release()
        print(f"\nDone — {saved} frames saved to: {FRAME_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                        help=f"Save every Nth frame (default: {DEFAULT_INTERVAL})")
    parser.add_argument("--max", type=int, default=DEFAULT_MAX,
                        help=f"Max frames to extract (default: {DEFAULT_MAX})")
    args = parser.parse_args()

    extract(args.interval, args.max)
