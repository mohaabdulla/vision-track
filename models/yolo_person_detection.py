"""YOLO person detection wrapper with CPU-safe fallback behavior."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

LOGGER = logging.getLogger(__name__)
PERSON_CLASS_ID = 0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "logs" / "ultralytics"))


@dataclass
class DetectionResult:
    """Normalized detection output consumed by tracking/counting code."""

    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    inference_ms: float


class YOLOPersonDetector:
    """Loads YOLO weights when available and filters detections to people."""

    def __init__(
        self,
        weights_path: str | Path = "models/checkpoints/best.pt",
        confidence_threshold: float = 0.35,
        image_size: int = 640,
        device: str | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Any | None = None
        self.backend = "opencv-fallback"
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._load_model()

    @property
    def using_cuda(self) -> bool:
        return self.device == "cuda" and torch.cuda.is_available()

    def _load_model(self) -> None:
        try:
            local_config = PROJECT_ROOT / "logs" / "ultralytics"
            local_config.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(local_config))
            from ultralytics import YOLO

            if self.weights_path.exists() and self.weights_path.stat().st_size < 1024:
                raise ValueError(f"{self.weights_path} is a placeholder checkpoint")
            source = str(self.weights_path) if self.weights_path.exists() else "yolov8n.pt"
            self.model = YOLO(source)
            self.model.to(self.device)
            self.backend = "ultralytics-yolo"
            LOGGER.info("Loaded YOLO model from %s on %s", source, self.device)
        except Exception as exc:  # pragma: no cover - depends on optional runtime deps
            self.model = None
            self.backend = "opencv-fallback"
            LOGGER.warning("YOLO unavailable; using OpenCV fallback detector: %s", exc)

    def detect(self, frame_bgr: np.ndarray, confidence_threshold: float | None = None) -> DetectionResult:
        threshold = confidence_threshold if confidence_threshold is not None else self.confidence_threshold
        start = time.perf_counter()

        if self.model is not None:
            try:
                result = self.model.predict(
                    frame_bgr,
                    imgsz=self.image_size,
                    conf=threshold,
                    classes=[PERSON_CLASS_ID],
                    device=self.device,
                    verbose=False,
                )[0]
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    return DetectionResult(
                        xyxy=np.empty((0, 4), dtype=np.float32),
                        confidence=np.empty((0,), dtype=np.float32),
                        class_id=np.empty((0,), dtype=np.int32),
                        inference_ms=(time.perf_counter() - start) * 1000,
                    )
                return DetectionResult(
                    xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
                    confidence=boxes.conf.cpu().numpy().astype(np.float32),
                    class_id=boxes.cls.cpu().numpy().astype(np.int32),
                    inference_ms=(time.perf_counter() - start) * 1000,
                )
            except Exception as exc:
                LOGGER.exception("YOLO inference failed; falling back for this frame: %s", exc)

        return self._detect_with_hog(frame_bgr, threshold, start)

    def _detect_with_hog(self, frame_bgr: np.ndarray, threshold: float, start: float) -> DetectionResult:
        scale = 640 / max(frame_bgr.shape[:2])
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale) if scale < 1 else frame_bgr
        rects, weights = self._hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(16, 16),
            scale=1.05,
        )
        xyxy: list[list[float]] = []
        conf: list[float] = []
        inv_scale = 1 / scale if scale < 1 else 1
        for (x, y, w, h), score in zip(rects, weights):
            confidence = float(min(max(score, 0.0), 1.0))
            if confidence >= threshold:
                xyxy.append([x * inv_scale, y * inv_scale, (x + w) * inv_scale, (y + h) * inv_scale])
                conf.append(confidence)

        return DetectionResult(
            xyxy=np.array(xyxy, dtype=np.float32).reshape((-1, 4)),
            confidence=np.array(conf, dtype=np.float32),
            class_id=np.full((len(xyxy),), PERSON_CLASS_ID, dtype=np.int32),
            inference_ms=(time.perf_counter() - start) * 1000,
        )


def export_quantized_onnx(
    weights_path: str | Path = "models/checkpoints/best.pt",
    output_path: str | Path = "models/checkpoints/best_quantized.onnx",
) -> bool:
    """Export YOLO to ONNX and dynamically quantize weights to QInt8."""

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from ultralytics import YOLO

        weights = Path(weights_path)
        if not weights.exists() or weights.stat().st_size < 1024:
            LOGGER.warning("Skipping ONNX export because %s is missing or a placeholder", weights)
            return False
        model = YOLO(str(weights))
        model.export(format="onnx", imgsz=320, dynamic=True, simplify=False)
        exported = weights.with_suffix(".onnx")
        if exported.exists():
            quantize_dynamic(
                model_input=str(exported),
                model_output=str(output_path),
                weight_type=QuantType.QInt8,
            )
        return Path(output_path).exists()
    except Exception as exc:  # pragma: no cover - optional optimization path
        LOGGER.exception("Quantized ONNX export failed: %s", exc)
        return False
