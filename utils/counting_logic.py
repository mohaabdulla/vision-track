"""ROI line counting for tracked people."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RoiCounter:
    """Counts tracked objects crossing a horizontal ROI line."""

    line_ratio: float = 0.55
    previous_side: dict[int, int] = field(default_factory=dict)
    entered: int = 0
    exited: int = 0

    def line_y(self, frame_height: int) -> int:
        return int(frame_height * self.line_ratio)

    def update(self, tracker_ids: np.ndarray, boxes_xyxy: np.ndarray, frame_height: int) -> tuple[int, int]:
        line_y = self.line_y(frame_height)
        for tracker_id, box in zip(tracker_ids.astype(int), boxes_xyxy):
            center_y = int((box[1] + box[3]) / 2)
            side = 1 if center_y >= line_y else -1
            previous = self.previous_side.get(int(tracker_id))
            if previous is not None and previous != side:
                if previous < side:
                    self.entered += 1
                else:
                    self.exited += 1
            self.previous_side[int(tracker_id)] = side
        return self.entered, self.exited

