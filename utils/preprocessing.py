"""Frame preprocessing helpers for YOLO-compatible inference."""

from __future__ import annotations

import cv2
import numpy as np


def resize_frame(frame: np.ndarray, width: int = 1280) -> np.ndarray:
    """Resize a frame while preserving aspect ratio."""

    if frame is None or frame.size == 0:
        raise ValueError("Cannot resize an empty frame")
    height, current_width = frame.shape[:2]
    if current_width <= width:
        return frame
    ratio = width / current_width
    return cv2.resize(frame, (width, int(height * ratio)), interpolation=cv2.INTER_AREA)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to normalized RGB float32 CHW tensor format."""

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    return np.transpose(normalized, (2, 0, 1))


def letterbox(frame: np.ndarray, size: int = 640, color: tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
    """Pad and resize frame to a square YOLO input size."""

    height, width = frame.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas

