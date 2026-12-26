"""Map the fixed network canvas, unpadded trajectory region and source frame."""
from dataclasses import dataclass

import cv2
import numpy as np

from .split_data import SIZE


def validate_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a nonempty H x W x 3 uint8 BGR image")


@dataclass(frozen=True)
class FrameGeometry:
    source_size: tuple[int, int]
    content_size: tuple[int, int]
    padding: tuple[int, int, int, int]  # left, top, right, bottom
    resize_mode: str

    @classmethod
    def for_frame(cls, frame, mode):
        validate_frame(frame)
        h, w = frame.shape[:2]
        width, height = SIZE
        if mode == "letterbox":
            scale = min(width / w, height / h)
            width, height = max(1, round(w * scale)), max(1, round(h * scale))
        elif mode != "stretch":
            raise ValueError(f"Unknown resize mode {mode!r}")
        dx, dy = SIZE[0] - width, SIZE[1] - height
        padding = (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2)
        return cls((w, h), (width, height), padding, mode)

    def prepare(self, rgb):
        """Finish all spatial operations before normalization, including direct resize."""
        if self.content_size == SIZE:
            return rgb if self.source_size == SIZE else cv2.resize(rgb, SIZE, interpolation=cv2.INTER_LINEAR)
        left, top, right, bottom = self.padding
        resized = cv2.resize(rgb, self.content_size, interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def content(self, array):
        if array is None or self.content_size == SIZE:
            return array
        left, top, _, _ = self.padding
        w, h = self.content_size
        return array[top:top + h, left:left + w]

    def source_mask(self, mask):
        if mask is None:
            return None
        cropped = self.content(mask)
        if self.source_size == self.content_size:
            return cropped
        return cv2.resize(cropped, self.source_size, interpolation=cv2.INTER_NEAREST_EXACT)

    def source_trajectory(self, data):
        """TrajectoryEngine runs on the content crop. Match OpenCV's pixel-centre convention."""
        def project(value, axis):
            if value is None:
                return None
            limit = self.source_size[axis]
            scale = limit / self.content_size[axis]
            position = np.clip((value + 0.5) * scale - 0.5, 0, limit - 1)
            return float(position) if np.isscalar(value) else np.rint(position).astype(np.int32)

        result = dict(data, coordinate_space="source", source_size=self.source_size, geometry=self)
        for side in ("left", "right"):
            for axis, name in enumerate(("x", "y")):
                key = f"{side}_{name}"
                result[key] = project(data.get(key), axis)
        result["lane_center_x"] = project(data.get("lane_center_x"), 0)
        result["camera_center_x"] = project(data.get("camera_center_x", self.content_size[0] // 2), 0)
        result["ref_y"] = project(data.get("ref_y"), 1)
        if result["lane_center_x"] is not None:
            result["offset_px"] = result["lane_center_x"] - result["camera_center_x"]
        if data.get("measurement_width_px") is not None:
            result["measurement_width_px"] *= self.source_size[0] / self.content_size[0]
        return result
