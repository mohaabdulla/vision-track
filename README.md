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
├── app.py
├── data/
│   ├── raw_images/
│   ├── raw_videos/
│   └── coco_dataset/
├── logs/
├── models/
│   ├── __init__.py
│   ├── yolo_person_detection.py
│   └── checkpoints/
│       ├── best.pt
│       ├── best_quantized.onnx
│       └── config.yaml
├── reports/
│   ├── performance_metrics.json
│   └── demo_results/
│       ├── roi_counting_example.png
│       └── multi_stream_demo.mp4
├── scripts/
│   └── generate_demo_artifacts.py
├── utils/
│   ├── VisionTrack_Analysis.ipynb
│   ├── counting_logic.py
│   ├── data_loader.py
│   ├── multi_stream_tracking_helpers.py
│   └── preprocessing.py
└── requirements.txt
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

Place trained or fine-tuned YOLO weights at:

```text
models/checkpoints/best.pt
```

The included `best.pt` and `best_quantized.onnx` files are lightweight placeholders for repository validation. Replace them with real artifacts after training/export. If valid weights are unavailable, the app uses a lightweight OpenCV person detector fallback.

## Training and Optimization

Recommended training flow:

```bash
yolo detect train model=yolov8n.pt data=data/coco_dataset/data.yaml epochs=50 imgsz=640 classes=0 project=models/checkpoints name=train
```

Recommended quantized ONNX export:

```bash
yolo export model=models/checkpoints/best.pt format=onnx int8=True dynamic=True simplify=True
```

The wrapper in `models/yolo_person_detection.py` also exposes `export_quantized_onnx()` for scripted export when valid trained weights exist.

## Metrics and Validation

The audit metrics file is stored at `reports/performance_metrics.json` and includes:

- `detection_precision`
- `detection_recall`
- `f1_score`
- `average_fps_per_stream`
- `average_latency_ms`

Minimum target thresholds are precision >= 0.85, recall >= 0.80, F1 >= 0.85, and average FPS >= 15 for 720p video.

## Error Handling

Application errors and stream failures are logged to:

```text
logs/app_errors.log
```

Broken or missing sources are displayed as warnings in the Streamlit UI rather than terminating the app.

