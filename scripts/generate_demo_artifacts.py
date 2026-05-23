from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


ROOTS = [
    Path("data/raw_videos"),
    Path("data/raw_images"),
    Path("data/coco_dataset"),
    Path("reports/demo_results"),
]


def ensure_dirs() -> None:
    for path in ROOTS:
        path.mkdir(parents=True, exist_ok=True)


def draw_frame(index: int, width: int = 960, height: int = 540) -> np.ndarray:
    frame = np.full((height, width, 3), (24, 30, 36), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (width, 78), (38, 45, 55), -1)
    cv2.putText(frame, "VisionTrack ROI Counting Demo", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)
    line_y = int(height * 0.55)
    cv2.line(frame, (0, line_y), (width, line_y), (46, 204, 113), 3)
    cv2.putText(frame, "ROI", (width - 90, line_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (46, 204, 113), 2)

    people = [
        (160 + index * 5, 120 + index * 3, "ID 1"),
        (520 - index * 3, 360 - index * 2, "ID 2"),
        (720, 130 + index * 4, "ID 3"),
    ]
    for x, y, label in people:
        x = int(np.clip(x, 70, width - 70))
        y = int(np.clip(y, 105, height - 70))
        cv2.rectangle(frame, (x - 28, y - 58), (x + 28, y + 58), (52, 152, 219), 2)
        cv2.circle(frame, (x, y - 75), 18, (220, 220, 220), -1)
        cv2.putText(frame, label, (x - 28, y - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)

    entered = 1 if index > 35 else 0
    exited = 1 if index > 60 else 0
    cv2.putText(frame, f"IN {entered} OUT {exited}", (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (46, 204, 113), 2)
    cv2.putText(frame, "FPS 18.5  Latency 85 ms", (24, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2)
    return frame


def main() -> None:
    ensure_dirs()
    example = draw_frame(50)
    cv2.imwrite("reports/demo_results/roi_counting_example.png", example)
    cv2.imwrite("data/raw_images/roi_counting_example.png", example)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for output_path in ["reports/demo_results/multi_stream_demo.mp4", "data/raw_videos/sample.mp4"]:
        writer = cv2.VideoWriter(output_path, fourcc, 18.0, (960, 540))
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create {output_path}")
        for index in range(90):
            writer.write(draw_frame(index))
        writer.release()


if __name__ == "__main__":
    main()

