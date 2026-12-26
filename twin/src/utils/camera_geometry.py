"""Camera assumptions in unpadded image coordinates, independent of model weights."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class CameraGeometry:
    """One field of view. A missing horizontal reference uses the legacy midpoint."""
    reference_width: int = 640
    reference_height: int = 360
    camera_center_x: Optional[float] = None
    horizon_y: float = 144.0
    lane_width_bottom_px: float = 250.0
    # Preserve the effective legacy 250 px * 1.5 cm/px scale.
    nominal_lane_width_cm: float = 375.0
    min_measurement_scale: float = .15

    def __post_init__(self):
        for name in ("reference_width", "reference_height"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        for name, value in vars(self).items():
            if name == "camera_center_x" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.camera_center_x is not None and not 0 <= self.camera_center_x <= self.reference_width - 1:
            raise ValueError("camera_center_x must be inside the reference image")
        if not 0 <= self.horizon_y < self.reference_height - 1:
            raise ValueError("horizon_y must be above the bottom row")
        if not .15 <= self.min_measurement_scale <= 1:
            raise ValueError("min_measurement_scale must be in [0.15, 1]")
        if not 0 < self.lane_width_bottom_px <= self.reference_width or self.nominal_lane_width_cm <= 0:
            raise ValueError("Expected a positive nominal lane width and a valid bottom pixel width")

    @classmethod
    def from_json(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("Camera geometry must be a JSON object")
        try:
            return cls(**values)
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid camera geometry: {exc}") from exc

    def resolve(self, width, height):
        """Scale for the same full view. Crop changes require a matching profile."""
        if width < 1 or height < 2:
            raise ValueError("Camera geometry needs at least two rows of content")
        center = width // 2 if self.camera_center_x is None else (
            (self.camera_center_x + .5) * width / self.reference_width - .5)
        horizon = self.horizon_y / self.reference_height * height
        if not 0 <= center <= width - 1 or horizon >= height - 1:
            raise ValueError("Camera reference or horizon is outside the resized content")
        lane_width = self.lane_width_bottom_px * width / self.reference_width
        if not math.isfinite(lane_width) or lane_width / 2 <= 0:
            raise ValueError("Invalid resolved lane width")
        scale = self.nominal_lane_width_cm / lane_width
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid resolved bottom-row scale")
        return ContentGeometry(center, horizon, lane_width / 2, scale, height, self.min_measurement_scale)


@dataclass(frozen=True)
class ContentGeometry:
    center_x: float
    horizon_y: float
    half_lane_px_bottom: float
    cm_per_pixel: float
    height: int
    min_measurement_scale: float

    def _raw_scale(self, row):
        return (row - self.horizon_y) / (self.height - 1 - self.horizon_y)

    def perspective_scale(self, row):
        """Bounded guidance scale for scalar rows or arrays of fit samples."""
        return np.clip(self._raw_scale(row), .15, 1.)

    def measurable(self, row):
        """Never invert a clamped projection to report physical units."""
        return (math.isfinite(row) and 0 <= row <= self.height - 1
                and self._raw_scale(row) >= self.min_measurement_scale)
