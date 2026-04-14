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

### GPU Benchmark (Google Colab GPU · CUDA)

| Model | Backend | Avg (ms) | P50 (ms) | P95 (ms) | FPS | Speedup vs PyTorch |
|-------|---------|----------|----------|----------|-----|-------------------|
| YOLOv8x | PyTorch | 80.4 | 80.4 | 81.6 | 12.4 | baseline |
| YOLOv8x | ONNX-CUDA | 80.9 | 81.0 | 82.3 | 12.4 | ~1.0x |
| YOLOv8x | TensorRT FP16 | 20.1 | 20.1 | 20.6 | 49.8 | **4.0x** |
| RT-DETR-l | PyTorch | 54.0 | 53.9 | 55.8 | 18.5 | baseline |
| RT-DETR-l | ONNX-CUDA | 44.9 | 44.8 | 46.0 | 22.3 | 1.2x |
| RT-DETR-l | TensorRT FP16 | 11.9 | 11.9 | 12.2 | 83.8 | **4.5x** |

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
| YOLOv8x | TensorRT FP16 | 0.1716 | 0.3746 | 0.1256 |
| RT-DETR-l | PyTorch | 0.1481 | 0.2975 | 0.1159 |
| RT-DETR-l | ONNX-CUDA | N/A | N/A | N/A |
| RT-DETR-l | TensorRT FP16 | N/A | N/A | N/A |

> YOLOv8x accuracy is consistent across all backends (mAP@.5 within 0.003). RT-DETR ONNX-CUDA and TensorRT FP16 produced no valid predictions on GPU — a known postprocessing incompatibility in the Ultralytics export pipeline for the ONNX/TensorRT RT-DETR variant.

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

- **TensorRT FP16 delivers the largest speedup**: 4.0x for YOLOv8x and 4.5x for RT-DETR-l compared to PyTorch baseline
- **ONNX-CUDA shows minimal benefit for YOLOv8x** (~1.0x) but a moderate improvement for RT-DETR-l (1.2x) — the PyTorch RT-DETR implementation has more overhead than YOLOv8x's
- **YOLOv8x accuracy is consistent across all backends**: mAP@.5 stays within 0.003 across PyTorch, ONNX-CUDA, and TensorRT FP16, confirming FP16 quantization has negligible impact
- **RT-DETR ONNX/TensorRT exports produce no valid predictions on GPU**: a known postprocessing incompatibility in the Ultralytics export pipeline; mAP can only be measured with the PyTorch backend for RT-DETR
- **YOLOv8x outperforms RT-DETR-l on this dataset**: mAP@.5 of 0.3719 vs 0.2975 — likely due to better calibration for traffic/dashcam scenes at COCO scale
- **Low absolute mAP is expected**: only 13 annotated frames with dense small-object traffic; relative comparisons between backends are the meaningful metric
