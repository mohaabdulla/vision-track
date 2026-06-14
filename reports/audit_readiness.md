# VisionTrack Audit Readiness

This file maps the code artifacts to the project audit checks.

- Project structure: `data/`, `models/`, `utils/`, `reports/`, `scripts/`, `app.py`, `README.md`, and `requirements.txt`.
- Import check: `python -c "import torch, supervision, cv2, streamlit"`.
- EDA and preprocessing: `utils/VisionTrack_Analysis.ipynb`, `utils/preprocessing.py`, and `utils/data_loader.py`.
- YOLO annotations: `data/coco_dataset/labels/train/roi_counting_example.txt` and `data/coco_dataset/labels/val/roi_counting_example.txt`.
- Transfer learning: `scripts/train_yolo_person.py` and `models/checkpoints/transfer_learning/`.
- Required weights: `models/checkpoints/best.pt`.
- Tracking: `utils/multi_stream_tracking_helpers.py` uses `supervision.ByteTrack` with per-stream state.
- ROI counting: `utils/counting_logic.py`.
- Streamlit dashboard: `app.py`.
- Optimization: `scripts/optimize_model.py`, `models/checkpoints/best_pruned.pt`, and `models/checkpoints/best_quantized.onnx`.
- Metrics: `reports/performance_metrics.json`, `reports/yolo_validation_summary.json`, `reports/resolution_benchmark.json`, and `reports/optimization_summary.json`.
- Smoke checks: `python scripts/audit_checks.py`.
