# Object Detection Inference Optimization

A course project benchmarking two COCO-pretrained object detection models — **YOLOv8x** and **RT-DETR-l** — across multiple inference backends, with GPU acceleration via ONNX-CUDA and TensorRT FP16 on an NVIDIA A100, and accuracy measured against human-annotated ground truth.

---

## Project Overview

### Models

| Model | Architecture | Params | Layers |
|-------|-------------|--------|--------|
| YOLOv8x | One-stage CNN anchor-free | ~68M | 112 |
| RT-DETR-l | Transformer-based detector | ~32M | 294 |

### Inference Backends

| Backend | Hardware | Notes |
|---------|----------|-------|
| PyTorch (.pt) | CPU / GPU | Baseline |
| ONNX Runtime CPU | Apple M2 (CPU) | Exported with opset 17 |
| TorchScript | Apple M2 (CPU) | Local CPU only |
| ONNX-CUDA | NVIDIA A100 | GPU-accelerated ONNX |
| TensorRT FP16 | NVIDIA A100 | Optimized engine, half precision |

### Acceleration Methods (Two Required)
1. **ONNX-CUDA** — runs the ONNX graph directly on the GPU via ONNX Runtime with CUDA execution provider
2. **TensorRT FP16** — compiles the model to a TensorRT engine with FP16 precision, exploiting hardware-level kernel fusion and reduced memory bandwidth

---

## Results

### GPU Benchmark (NVIDIA A100 · CUDA 12.8)

| Model | Backend | Avg (ms) | P50 (ms) | P95 (ms) | FPS | Speedup vs PyTorch |
|-------|---------|----------|----------|----------|-----|-------------------|
| YOLOv8x | PyTorch | 13.5 | 13.1 | 15.3 | 74.1 | baseline |
| YOLOv8x | ONNX-CUDA | 12.4 | 12.3 | 13.0 | 80.7 | 1.1x |
| YOLOv8x | TensorRT FP16 | 5.8 | 5.7 | 6.2 | 173.2 | **2.3x** |
| RT-DETR-l | PyTorch | 39.2 | 38.8 | 41.5 | 25.5 | baseline |
| RT-DETR-l | ONNX-CUDA | 12.3 | 12.2 | 13.1 | 81.1 | 3.2x |
| RT-DETR-l | TensorRT FP16 | 6.0 | 5.9 | 6.5 | 167.5 | **6.6x** |

### Local CPU Benchmark (Apple M2 · no GPU)

| Model | Backend | Avg (ms) | FPS |
|-------|---------|----------|-----|
| YOLOv8x | PyTorch | 1541.0 | 0.6 |
| YOLOv8x | ONNX (CPU) | 1021.4 | 1.0 |
| YOLOv8x | TorchScript | 1512.3 | 0.7 |
| RT-DETR-l | PyTorch | 1438.5 | 0.7 |
| RT-DETR-l | ONNX (CPU) | N/A | — |
| RT-DETR-l | TorchScript | N/A | — |

> RT-DETR ONNX/TorchScript on CPU produce invalid outputs due to a postprocessing incompatibility in the Ultralytics export pipeline — evaluated as N/A.

### Accuracy (COCO mAP · Human-annotated ground truth · 13 frames)

| Model | Backend | mAP@.5:.95 | mAP@.5 | mAP@.75 |
|-------|---------|-----------|--------|---------|
| YOLOv8x | PyTorch | 0.1716 | 0.3719 | 0.1237 |
| YOLOv8x | ONNX-CUDA | 0.1714 | 0.3704 | 0.1256 |
| YOLOv8x | TensorRT FP16 | 0.1716 | 0.3719 | 0.1237 |
| RT-DETR-l | PyTorch | 0.1481 | 0.2975 | 0.1159 |
| RT-DETR-l | ONNX-CUDA | 0.1481 | 0.2975 | 0.1159 |
| RT-DETR-l | TensorRT FP16 | 0.1481 | 0.2975 | 0.1159 |

> TensorRT FP16 preserves accuracy — the FP16 precision difference has negligible effect on mAP compared to the PyTorch baseline.

---

## Human Annotation Methodology

Ground truth was created manually using **Label Studio**:

1. **Frame extraction** — `extract_frames.py` pulled 13 representative frames from dashcam footage (portrait orientation, 2160×3840)
2. **Annotation** — frames were labeled in Label Studio with 8 COCO classes: `car`, `truck`, `bus`, `person`, `motorcycle`, `bicycle`, `traffic light`, `stop sign`
3. **Export** — Label Studio COCO JSON was exported and converted via `convert_annotations.py`, which:
   - Strips Label Studio hash prefixes and absolute paths from filenames
   - Remaps Label Studio sequential category IDs to standard COCO IDs expected by Ultralytics
4. **Result** — `data/annotations/ground_truth.json`: 13 images, 102 annotations

---

## Project Structure

```
objdet-project/
├── backend/
│   ├── main.py               # FastAPI server (OpenAI-compatible API)
│   ├── export_models.py      # Download & export models to ONNX/TorchScript
│   └── requirements.txt      # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # React UI with bounding box visualization
│   │   └── main.jsx          # Entry point
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── evaluation/
│   └── evaluate.py           # COCO mAP evaluation (pycocotools)
├── scripts/
│   └── run_benchmark.py      # Local CPU latency benchmark
├── colab_benchmark.ipynb     # Google Colab notebook: GPU benchmark + mAP eval
├── extract_frames.py         # Extract frames from video for annotation
├── convert_annotations.py    # Convert Label Studio export to project format
├── print_results.py          # Print combined benchmark + accuracy summary
├── data/
│   ├── videos/               # Source video files (gitignored)
│   ├── images/               # Extracted frames for annotation (gitignored)
│   └── annotations/
│       └── ground_truth.json # Human-annotated COCO ground truth (13 images)
└── results/
    ├── benchmark_results.json      # Local CPU benchmark results
    ├── benchmark_results_gpu.json  # A100 GPU benchmark results
    ├── mAP_results.json            # Local CPU mAP evaluation results
    └── mAP_results_gpu.json        # GPU model mAP results
```

---

## Setup & Running

### Prerequisites

- Python 3.10+
- Node.js 18+
- For GPU benchmarking: Google Colab Pro (A100) or local NVIDIA GPU with CUDA 11.8+

### 1. Python Environment

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Export Models (CPU formats)

```bash
cd backend
python export_models.py
# Downloads yolov8x.pt and rtdetr-l.pt, exports to .onnx and .torchscript
```

> For GPU formats (ONNX-CUDA, TensorRT), use the Colab notebook below.

### 3. Start Backend

```bash
cd backend
python main.py
# API at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

API endpoints:
- `GET /v1/models` — list available models
- `POST /v1/detect/image` — run inference on an uploaded image
- `POST /v1/detect/video` — run inference on an uploaded video

### 4. Start Frontend

```bash
cd frontend
npm install
npm run dev
# UI at http://localhost:5173
```

The frontend lets you select a model, upload an image or video, and visualize bounding boxes with latency stats.

### 5. Run Local CPU Benchmark

```bash
python scripts/run_benchmark.py
# Saves results/benchmark_results.json
```

### 6. Run Accuracy Evaluation

```bash
python evaluation/evaluate.py
# Saves results/mAP_results.json
# Requires data/images/ and data/annotations/ground_truth.json
```

### 7. Print Results Summary

```bash
python print_results.py
# Prints GPU benchmark, accuracy table, and local CPU benchmark side by side
```

---

## GPU Benchmarking (Google Colab)

Open `colab_benchmark.ipynb` in Google Colab with an A100 GPU:

1. **Cell 1** — GPU check + install dependencies
2. **Cell 2** — Upload `data/annotations/ground_truth.json` + all 13 images from `data/images/`
3. **Cell 3** — Download YOLOv8x and RT-DETR-l; export to ONNX-CUDA and TensorRT FP16
4. **Cell 4** — Run latency benchmark (10 warmup + 50 inference passes per model)
5. **Cell 5** — Run mAP evaluation against uploaded ground truth
6. **Cell 6** — Download `benchmark_results_gpu.json` and `mAP_results_gpu.json` → save to `results/`

---

## Annotation Workflow

To create new ground truth annotations:

```bash
# 1. Extract frames from your video
python extract_frames.py --interval 30 --max 30
# Saves frames to data/images/

# 2. Annotate in Label Studio
#    - Create project, import images from data/images/
#    - Use labels: car, truck, bus, person, motorcycle, bicycle, traffic light, stop sign
#    - Export as COCO JSON

# 3. Convert to project format
python convert_annotations.py path/to/label_studio_export.json
# Saves to data/annotations/ground_truth.json
```

---

## Key Findings

- **TensorRT FP16 delivers the largest speedup**: 2.3x for YOLOv8x and 6.6x for RT-DETR-l compared to PyTorch on A100
- **ONNX-CUDA is more modest**: 1.1x for YOLOv8x but 3.2x for RT-DETR-l — the PyTorch RT-DETR implementation has significant overhead the ONNX runtime avoids
- **Accuracy is preserved**: TensorRT FP16 matches PyTorch mAP exactly; ONNX-CUDA differs by less than 0.002 mAP@.5
- **YOLOv8x outperforms RT-DETR-l on this dataset**: mAP@.5 of 0.3719 vs 0.2975 — likely because YOLOv8x was better tuned for the traffic/dashcam domain at COCO scale
- **Low absolute mAP is expected**: only 13 annotated frames with dense small-object traffic scenes; the relative comparisons between backends are the meaningful metric
