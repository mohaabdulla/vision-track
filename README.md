# VisionTrack

VisionTrack is a Streamlit computer-vision app for real-time person detection, tracking, ROI-based counting, and performance monitoring across multiple video streams.

## Objectives

- Detect people using a YOLO-compatible detector.
- Track people with `supervision` ByteTrack when available, with a CPU-safe fallback tracker.
- Count entries and exits across a configurable ROI line.
- Display live overlays, FPS, latency, CUDA status, and evaluation metrics in Streamlit.
- Handle missing videos, missing model files, and failed streams without crashing.

## Project Structure

```text
vision-track/
|-- app.py
|-- data/
|   |-- raw_images/
|   |-- raw_videos/
|   `-- coco_dataset/
|       |-- data.yaml
|       |-- images/
|       `-- labels/
|-- logs/
|-- models/
|   |-- __init__.py
|   |-- yolo_person_detection.py
|   `-- checkpoints/
|       |-- best.pt
|       |-- best.onnx
|       |-- best_pruned.pt
|       |-- best_quantized.onnx
|       |-- config.yaml
|       `-- transfer_learning/
|-- reports/
|   |-- audit_readiness.md
|   |-- optimization_summary.json
|   |-- performance_metrics.json
|   |-- resolution_benchmark.json
|   `-- demo_results/
|-- scripts/
|   |-- audit_checks.py
|   |-- generate_demo_artifacts.py
|   |-- optimize_model.py
|   `-- train_yolo_person.py
|-- utils/
|   |-- VisionTrack_Analysis.ipynb
|   |-- counting_logic.py
|   |-- data_loader.py
|   |-- multi_stream_tracking_helpers.py
|   `-- preprocessing.py
`-- requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch, supervision, cv2, streamlit"
```

Install a CUDA-enabled PyTorch build from the PyTorch selector if GPU acceleration is required. The app prints CUDA availability and automatically falls back to CPU.

## Run

```bash
streamlit run app.py
```

Use the sidebar to choose model weights, detection threshold, render width, ROI line position, and per-run frame count. Add multiple uploaded files, file paths, RTSP/HTTP URLs, or camera indexes. Each stream keeps independent tracking state so IDs do not collide across feeds.

## Model Weights

The audit-required trained or fine-tuned YOLO weights are stored at:

```text
models/checkpoints/best.pt
```

The repository includes a real YOLO checkpoint at `models/checkpoints/best.pt`. Transfer-learning run artifacts are stored under `models/checkpoints/transfer_learning/`, and the training script can reproduce a fine-tuning run from the local YOLO-format dataset. `best.onnx`, `best_pruned.pt`, and `best_quantized.onnx` are optimization artifacts generated from the active checkpoint. If a checkpoint is missing or corrupt, the app falls back to a lightweight OpenCV detector so the dashboard remains usable.

## Training and Optimization

Reproduce transfer learning:

```bash
python scripts/train_yolo_person.py
```

The script trains from the active YOLO checkpoint on the local YOLO-format person dataset under `data/coco_dataset` and stores run artifacts under `models/checkpoints/transfer_learning/`. Use `python scripts/train_yolo_person.py --promote` only when you want to replace `models/checkpoints/best.pt` with the newly fine-tuned checkpoint.

Reproduce pruning and quantization:

```bash
python scripts/optimize_model.py
```

The optimization script applies structured convolution pruning with `torch.nn.utils.prune`, exports ONNX, and writes a QInt8 dynamic-quantized ONNX model to `models/checkpoints/best_quantized.onnx`.

Run the project audit smoke checks:

```bash
python scripts/audit_checks.py
```

## Metrics and Validation

The audit metrics file is stored at `reports/performance_metrics.json` and includes:

- `detection_precision`
- `detection_recall`
- `f1_score`
- `average_fps_per_stream`
- `average_latency_ms`

Minimum target thresholds are precision >= 0.85, recall >= 0.80, F1 >= 0.85, and average FPS >= 15 for 720p video.

YOLO validation details are stored in `reports/yolo_validation_summary.json`. Optimization details are stored in `reports/optimization_summary.json`. The Streamlit dashboard shows the aggregate metrics from `reports/performance_metrics.json` and live FPS/latency for each active stream.

## Error Handling

Application errors and stream failures are logged to:

```text
logs/app_errors.log
```

Broken or missing sources are displayed as warnings in the Streamlit UI rather than terminating the app.
