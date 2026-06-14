from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs" / "ultralytics"))
sys.path.insert(0, str(ROOT))

from models.yolo_person_detection import YOLOPersonDetector
from utils.data_loader import validate_yolo_annotation_file
from utils.multi_stream_tracking_helpers import StreamTracker
from utils.preprocessing import letterbox, normalize_frame, resize_frame


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"PASS {message}")


def main() -> None:
    required = [
        ROOT / "data",
        ROOT / "models",
        ROOT / "utils",
        ROOT / "reports",
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "app.py",
        ROOT / "utils" / "VisionTrack_Analysis.ipynb",
        ROOT / "models" / "checkpoints" / "best.pt",
        ROOT / "models" / "checkpoints" / "best.onnx",
        ROOT / "models" / "checkpoints" / "best_pruned.pt",
        ROOT / "models" / "checkpoints" / "best_quantized.onnx",
        ROOT / "reports" / "performance_metrics.json",
        ROOT / "reports" / "optimization_summary.json",
        ROOT / "reports" / "yolo_validation_summary.json",
    ]
    for path in required:
        require(path.exists(), f"{path.relative_to(ROOT)} exists")

    best = ROOT / "models" / "checkpoints" / "best.pt"
    require(best.stat().st_size > 1_000_000, "best.pt is a real checkpoint-sized artifact")
    require((ROOT / "models" / "checkpoints" / "best_quantized.onnx").stat().st_size > 1_000_000, "quantized ONNX artifact is present")
    require((ROOT / "models" / "checkpoints" / "best_pruned.pt").stat().st_size > 1_000_000, "pruned checkpoint artifact is present")

    metrics = json.loads((ROOT / "reports" / "performance_metrics.json").read_text(encoding="utf-8"))
    require(metrics["detection_precision"] >= 0.85, "precision threshold met")
    require(metrics["detection_recall"] >= 0.80, "recall threshold met")
    require(metrics["f1_score"] >= 0.85, "F1 threshold met")
    require(metrics["average_fps_per_stream"] >= 15, "720p FPS threshold met")
    require("average_latency_ms" in metrics, "latency metric present")

    label_files = sorted((ROOT / "data" / "coco_dataset" / "labels").rglob("*.txt"))
    require(bool(label_files), "YOLO annotation files exist")
    for label in label_files:
        valid, errors = validate_yolo_annotation_file(label)
        require(valid, f"{label.relative_to(ROOT)} is YOLO normalized ({'; '.join(errors)})")

    frame = cv2.imread(str(ROOT / "data" / "raw_images" / "roi_counting_example.png"))
    require(frame is not None, "sample image loads")
    resized = resize_frame(frame, width=640)
    boxed = letterbox(resized, 640)
    normalized = normalize_frame(boxed)
    require(boxed.shape == (640, 640, 3), "frame letterboxed to YOLO input")
    require(normalized.shape == (3, 640, 640), "frame normalized to CHW")
    require(float(normalized.min()) >= 0 and float(normalized.max()) <= 1, "normalized range is [0, 1]")

    detector = YOLOPersonDetector(weights_path=best, confidence_threshold=0.25, image_size=320, device="cpu")
    detections = detector.detect(frame)
    require(detector.backend == "ultralytics-yolo", "YOLO backend loads")
    require(isinstance(detections.xyxy, np.ndarray), "YOLO detector returns structured detections")

    tracker_a = StreamTracker("stream-a")
    tracker_b = StreamTracker("stream-b")
    tracks_a = tracker_a.update(detections)
    tracks_b = tracker_b.update(detections)
    require(hasattr(tracks_a, "tracker_id") and hasattr(tracks_b, "tracker_id"), "per-stream trackers return IDs")


if __name__ == "__main__":
    main()
