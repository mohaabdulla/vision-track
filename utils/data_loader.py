"""Data loading and YOLO annotation validation helpers."""

from __future__ import annotations

from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_media_files(root: str | Path) -> list[Path]:
    base = Path(root)
    if not base.exists():
        return []
    return sorted(
        path for path in base.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
    )


def open_video_source(source: str | int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video source: {source}")
    return cap


def validate_yolo_annotation_file(path: str | Path) -> tuple[bool, list[str]]:
    """Validate YOLO txt annotations: class x_center y_center width height."""

    errors: list[str] = []
    annotation_path = Path(path)
    if not annotation_path.exists():
        return False, [f"Missing annotation file: {annotation_path}"]
    for line_no, raw_line in enumerate(annotation_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 fields, found {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"line {line_no}: fields must be numeric")
            continue
        if class_id < 0:
            errors.append(f"line {line_no}: class id must be non-negative")
        if any(value < 0 or value > 1 for value in values):
            errors.append(f"line {line_no}: bbox values must be normalized to [0, 1]")
    return not errors, errors

