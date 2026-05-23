"""Tracking helpers built around supervision with a lightweight fallback."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from models.yolo_person_detection import DetectionResult
from utils.counting_logic import RoiCounter


@dataclass
class TrackResult:
    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    tracker_id: np.ndarray


@dataclass
class StreamMetrics:
    fps: float = 0.0
    latency_ms: float = 0.0
    frames_processed: int = 0
    errors: int = 0


class StreamTracker:
    """Per-stream tracker to avoid ID collisions between video feeds."""

    def __init__(self, stream_id: str, roi_line_ratio: float = 0.55) -> None:
        self.stream_id = stream_id
        self.roi_counter = RoiCounter(line_ratio=roi_line_ratio)
        self.metrics = StreamMetrics()
        self._fallback_next_id = 1
        self._fallback_tracks: dict[int, tuple[float, float]] = {}
        try:
            import supervision as sv

            self._sv = sv
            self._tracker = sv.ByteTrack()
        except Exception:
            self._sv = None
            self._tracker = None

    def update(self, detections: DetectionResult, tracking_enabled: bool = True) -> TrackResult:
        if not tracking_enabled or len(detections.xyxy) == 0:
            return TrackResult(
                detections.xyxy,
                detections.confidence,
                detections.class_id,
                np.arange(1, len(detections.xyxy) + 1, dtype=np.int32),
            )

        if self._tracker is not None and self._sv is not None:
            sv_detections = self._sv.Detections(
                xyxy=detections.xyxy,
                confidence=detections.confidence,
                class_id=detections.class_id,
            )
            tracked = self._tracker.update_with_detections(sv_detections)
            tracker_id = tracked.tracker_id
            if tracker_id is None:
                tracker_id = np.arange(1, len(tracked.xyxy) + 1, dtype=np.int32)
            return TrackResult(tracked.xyxy, tracked.confidence, tracked.class_id, tracker_id.astype(np.int32))

        return self._fallback_update(detections)

    def _fallback_update(self, detections: DetectionResult) -> TrackResult:
        ids: list[int] = []
        next_tracks: dict[int, tuple[float, float]] = {}
        for box in detections.xyxy:
            center = ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)
            matched_id = None
            best_distance = 80.0
            for track_id, previous_center in self._fallback_tracks.items():
                distance = np.linalg.norm(np.array(center) - np.array(previous_center))
                if distance < best_distance:
                    best_distance = float(distance)
                    matched_id = track_id
            if matched_id is None:
                matched_id = self._fallback_next_id
                self._fallback_next_id += 1
            ids.append(matched_id)
            next_tracks[matched_id] = center
        self._fallback_tracks = next_tracks
        return TrackResult(
            detections.xyxy,
            detections.confidence,
            detections.class_id,
            np.array(ids, dtype=np.int32),
        )


def draw_overlays(
    frame: np.ndarray,
    tracks: TrackResult,
    entered: int,
    exited: int,
    fps: float,
    latency_ms: float,
    roi_line_ratio: float,
) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    line_y = int(height * roi_line_ratio)
    cv2.line(output, (0, line_y), (width, line_y), (46, 204, 113), 2)
    for box, conf, track_id in zip(tracks.xyxy.astype(int), tracks.confidence, tracks.tracker_id):
        x1, y1, x2, y2 = box.tolist()
        cv2.rectangle(output, (x1, y1), (x2, y2), (52, 152, 219), 2)
        label = f"ID {int(track_id)} person {conf:.2f}"
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(output, f"IN {entered} OUT {exited}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (46, 204, 113), 2)
    cv2.putText(output, f"FPS {fps:.1f}  Latency {latency_ms:.0f} ms", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return output

