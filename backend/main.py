"""
FastAPI backend for object detection inference.
Supports multiple models and acceleration backends.
OpenAI-compatible-style API design.

Usage:
    python main.py
    # or: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import base64
import os
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Object Detection API",
    description="OpenAI-compatible object detection inference service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "yolov8x-pytorch":      {"path": "yolov8x.pt",           "type": "pytorch"},
    "yolov8x-onnx":         {"path": "yolov8x.onnx",         "type": "onnx"},
    "yolov8x-torchscript":  {"path": "yolov8x.torchscript",  "type": "torchscript"},
    "yolov8x-tensorrt":     {"path": "yolov8x.engine",       "type": "tensorrt"},
    "rtdetr-l-pytorch":     {"path": "rtdetr-l.pt",          "type": "pytorch"},
    "rtdetr-l-onnx":        {"path": "rtdetr-l.onnx",        "type": "onnx"},
    "rtdetr-l-torchscript": {"path": "rtdetr-l.torchscript", "type": "torchscript"},
    "rtdetr-l-tensorrt":    {"path": "rtdetr-l.engine",      "type": "tensorrt"},
}

loaded_models: dict[str, YOLO] = {}


def get_model(name: str) -> YOLO:
    if name not in MODEL_CONFIGS:
        raise HTTPException(404, f"Unknown model: {name}")
    if name not in loaded_models:
        cfg = MODEL_CONFIGS[name]
        if not os.path.exists(cfg["path"]):
            raise HTTPException(404, f"Model file not found: {cfg['path']}. Run export_models.py first.")
        print(f"  Loading {name} from {cfg['path']}...")
        loaded_models[name] = YOLO(cfg["path"])
    return loaded_models[name]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_detection(model: YOLO, image: np.ndarray, conf: float = 0.25):
    start = time.perf_counter()
    results = model(image, conf=conf, verbose=False)
    latency_ms = (time.perf_counter() - start) * 1000

    num_classes = len(model.names)
    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id >= num_classes:  # RT-DETR bug: skip invalid class IDs
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # RT-DETR returns normalized [0,1] coords on non-square images;
            # scale to pixel space if needed
            if max(x1, y1, x2, y2) < 2.0:
                h, w = image.shape[:2]
                x1, y1, x2, y2 = x1*w, y1*h, x2*w, y2*h
            detections.append({
                "bbox": {"x1": round(x1, 2), "y1": round(y1, 2),
                         "x2": round(x2, 2), "y2": round(y2, 2)},
                "confidence": round(float(box.conf[0]), 4),
                "class_id": cls_id,
                "class_name": model.names[cls_id],
            })
    return detections, latency_ms


def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    img = image.copy()
    colors: dict[int, tuple] = {}
    for det in detections:
        cid = det["class_id"]
        if cid not in colors:
            np.random.seed(cid)
            colors[cid] = tuple(int(c) for c in np.random.randint(80, 255, 3))
        color = colors[cid]
        b = det["bbox"]
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def numpy_to_base64(img: np.ndarray, fmt: str = ".jpg") -> str:
    _, buf = cv2.imencode(fmt, img)
    return base64.b64encode(buf).decode("utf-8")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": n, "object": "model", "type": c["type"],
             "available": os.path.exists(c["path"])}
            for n, c in MODEL_CONFIGS.items()
        ],
    }


@app.post("/v1/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    model: str = Query("yolov8x-pytorch"),
    confidence: float = Query(0.25, ge=0.01, le=1.0),
    return_image: bool = Query(True),
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode image")

    det_model = get_model(model)
    detections, latency_ms = run_detection(det_model, image, conf=confidence)

    response = {
        "id": f"det-{uuid.uuid4().hex[:8]}",
        "object": "detection.result",
        "model": model,
        "latency_ms": round(latency_ms, 2),
        "detections": detections,
        "num_detections": len(detections),
    }
    if return_image:
        response["annotated_image"] = numpy_to_base64(draw_detections(image, detections))
    return response


@app.post("/v1/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    model: str = Query("yolov8x-pytorch"),
    confidence: float = Query(0.25, ge=0.01, le=1.0),
    frame_interval: int = Query(1, ge=1),
    max_frames: int = Query(100, ge=1, le=500),
):
    tmp_path = f"/tmp/{uuid.uuid4().hex}.mp4"
    contents = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(contents)

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        os.remove(tmp_path)
        raise HTTPException(400, "Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    det_model = get_model(model)

    frame_results = []
    latencies = []
    frame_idx = 0
    processed = 0

    while processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            detections, latency_ms = run_detection(det_model, frame, conf=confidence)
            latencies.append(latency_ms)
            annotated = draw_detections(frame, detections)
            frame_results.append({
                "frame_index": frame_idx,
                "timestamp_s": round(frame_idx / fps, 3) if fps > 0 else 0,
                "latency_ms": round(latency_ms, 2),
                "num_detections": len(detections),
                "detections": detections,
                "annotated_image": numpy_to_base64(annotated),
            })
            processed += 1
        frame_idx += 1

    cap.release()
    os.remove(tmp_path)

    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    return {
        "id": f"vdet-{uuid.uuid4().hex[:8]}",
        "object": "detection.video_result",
        "model": model,
        "video_fps": round(fps, 2),
        "total_video_frames": total_frames,
        "frames_processed": processed,
        "avg_latency_ms": round(avg_lat, 2),
        "total_latency_ms": round(sum(latencies), 2),
        "effective_fps": round(1000 / avg_lat, 2) if avg_lat > 0 else 0,
        "frames": frame_results,
    }


@app.get("/v1/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting Object Detection API...")
    print("   Docs: http://localhost:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
