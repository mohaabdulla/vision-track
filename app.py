from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from models.yolo_person_detection import YOLOPersonDetector
from utils.multi_stream_tracking_helpers import StreamTracker, draw_overlays
from utils.preprocessing import resize_frame


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / "app_errors.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("visiontrack.app")


st.set_page_config(page_title="VisionTrack", layout="wide")


@st.cache_resource(show_spinner=False)
def load_detector(weights_path: str, confidence: float, image_size: int) -> YOLOPersonDetector:
    return YOLOPersonDetector(weights_path=weights_path, confidence_threshold=confidence, image_size=image_size)


def save_uploaded_video(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.close()
    return temp.name


def source_from_text(raw_source: str) -> str | int:
    raw_source = raw_source.strip()
    if raw_source.isdigit():
        return int(raw_source)
    return raw_source


def read_metrics() -> dict:
    path = Path("reports/performance_metrics.json")
    if not path.exists():
        return {}
    try:
        import json

        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.exception("Unable to read performance metrics: %s", exc)
        return {}


def process_stream(
    stream_name: str,
    source: str | int,
    detector: YOLOPersonDetector,
    confidence: float,
    max_width: int,
    detection_enabled: bool,
    tracking_enabled: bool,
    counting_enabled: bool,
    roi_line_ratio: float,
    frame_limit: int,
) -> None:
    placeholder = st.empty()
    stats_placeholder = st.empty()
    error_placeholder = st.empty()
    tracker = StreamTracker(stream_name, roi_line_ratio=roi_line_ratio)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        message = f"{stream_name}: failed to open source {source}"
        LOGGER.error(message)
        error_placeholder.warning(message)
        return

    frame_count = 0
    previous_time = time.perf_counter()
    try:
        while frame_count < frame_limit:
            ok, frame = cap.read()
            if not ok:
                if frame_count == 0:
                    error_placeholder.warning(f"{stream_name}: no frames were available from this source.")
                break

            frame = resize_frame(frame, width=max_width)
            start = time.perf_counter()
            if detection_enabled:
                detections = detector.detect(frame, confidence_threshold=confidence)
                tracks = tracker.update(detections, tracking_enabled=tracking_enabled)
            else:
                from models.yolo_person_detection import DetectionResult
                from utils.multi_stream_tracking_helpers import TrackResult

                detections = DetectionResult(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    confidence=np.empty((0,), dtype=np.float32),
                    class_id=np.empty((0,), dtype=np.int32),
                    inference_ms=0.0,
                )
                tracks = TrackResult(detections.xyxy, detections.confidence, detections.class_id, np.empty((0,), dtype=np.int32))

            entered, exited = (0, 0)
            if counting_enabled and len(tracks.xyxy) > 0:
                entered, exited = tracker.roi_counter.update(tracks.tracker_id, tracks.xyxy, frame.shape[0])

            latency_ms = (time.perf_counter() - start) * 1000
            now = time.perf_counter()
            fps = 1 / max(now - previous_time, 1e-6)
            previous_time = now
            output = draw_overlays(frame, tracks, entered, exited, fps, latency_ms, roi_line_ratio)

            placeholder.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
            stats_placeholder.metric("FPS / latency", f"{fps:.1f} FPS", f"{latency_ms:.0f} ms")
            frame_count += 1
            time.sleep(0.001)
    except Exception as exc:
        LOGGER.exception("%s crashed during processing: %s", stream_name, exc)
        error_placeholder.error(f"{stream_name}: processing failed. See logs/app_errors.log.")
    finally:
        cap.release()


def main() -> None:
    st.title("VisionTrack")
    st.caption("Real-time person detection, tracking, ROI counting, and multi-stream performance monitoring.")

    with st.sidebar:
        st.header("Runtime")
        st.write(f"Using CUDA: `{torch.cuda.is_available()}`")
        weights_path = st.text_input("YOLO weights", "models/checkpoints/best.pt")
        image_size = st.select_slider("YOLO image size", options=[320, 416, 512, 640, 960], value=640)
        confidence = st.slider("Detection threshold", 0.05, 0.95, 0.35, 0.05)
        max_width = st.select_slider("Render width", options=[640, 960, 1280, 1920], value=960)
        roi_line_ratio = st.slider("ROI line position", 0.2, 0.85, 0.55, 0.05)
        frame_limit = st.slider("Frames per run", 30, 900, 240, 30)

        st.header("Features")
        detection_enabled = st.toggle("Detection", True)
        tracking_enabled = st.toggle("Tracking", True)
        counting_enabled = st.toggle("ROI counting", True)

    detector = load_detector(weights_path, confidence, image_size)

    metrics = read_metrics()
    if metrics:
        cols = st.columns(5)
        cols[0].metric("Precision", f"{metrics.get('detection_precision', 0):.2f}")
        cols[1].metric("Recall", f"{metrics.get('detection_recall', 0):.2f}")
        cols[2].metric("F1", f"{metrics.get('f1_score', 0):.2f}")
        cols[3].metric("Avg FPS", f"{metrics.get('average_fps_per_stream', 0):.1f}")
        cols[4].metric("Avg latency", f"{metrics.get('average_latency_ms', 0):.0f} ms")

    st.info(f"Detector backend: {detector.backend} on {detector.device}")

    source_mode = st.radio("Input mode", ["Upload videos", "Paths / camera indexes"], horizontal=True)
    stream_sources: list[tuple[str, str | int]] = []
    if source_mode == "Upload videos":
        uploads = st.file_uploader("Upload one or more video files", type=["mp4", "mov", "avi", "mkv", "webm"], accept_multiple_files=True)
        for index, upload in enumerate(uploads or [], start=1):
            stream_sources.append((f"Stream {index}: {upload.name}", save_uploaded_video(upload)))
    else:
        raw_sources = st.text_area("One source per line", "data/raw_videos/sample.mp4\n0")
        for index, raw_source in enumerate([line for line in raw_sources.splitlines() if line.strip()], start=1):
            stream_sources.append((f"Stream {index}", source_from_text(raw_source)))

    if not stream_sources:
        st.warning("Add a video upload, file path, RTSP/HTTP URL, or camera index to start processing.")
        return

    selected = st.multiselect(
        "Active streams",
        options=[name for name, _ in stream_sources],
        default=[name for name, _ in stream_sources[:2]],
    )
    active_sources = [(name, source) for name, source in stream_sources if name in selected]

    tabs = st.tabs([name for name, _ in active_sources])
    for tab, (name, source) in zip(tabs, active_sources):
        with tab:
            process_stream(
                name,
                source,
                detector,
                confidence,
                max_width,
                detection_enabled,
                tracking_enabled,
                counting_enabled,
                roi_line_ratio,
                frame_limit,
            )

    with st.expander("Performance report"):
        if metrics:
            st.dataframe(pd.DataFrame([metrics]), use_container_width=True)
        else:
            st.write("No metrics file found at reports/performance_metrics.json.")


if __name__ == "__main__":
    main()
