"""Geometry checks for a region used as a substitute for fitted lane boundaries."""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


@dataclass(frozen=True)
class FallbackPolicy:
    """Fractions refer to the unpadded frame. These are demo heuristics, not camera calibration."""
    min_area: float = .02
    center_half_width: float = .04
    min_height: float = 1 / 12
    min_width: float = .08
    max_width: float = .85
    min_component_share: float = .65
    min_row_fill: float = .70
    max_width_jump: float = .35
    max_displacement: float = .20

    def __post_init__(self):
        for name, value in vars(self).items():
            if not 0 < value <= 1:
                raise ValueError(f"Invalid fallback fraction {name}={value}")
        if self.min_width >= self.max_width or self.center_half_width > .5:
            raise ValueError("Invalid fallback width limits")

    def select(self, mask, *, center_x=None):
        """Return (component, centroid, reason). A rejected region cannot supply a target."""
        h, w = mask.shape
        if center_x is None:
            center_x = w // 2
        start = int(.55 * h)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count <= 1:
            return None, None, "empty"
        component = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        near = component[start:]
        area = np.count_nonzero(near)
        if area < ceil(self.min_area * w * h):
            return None, None, "small_component"
        if area < self.min_component_share * np.count_nonzero(mask[start:]):
            return None, None, "fragmented"

        ys, xs = np.nonzero(near)
        x, y = float(xs.mean()), float(ys.mean() + start)
        if not component[round(y), round(x)]:
            return None, None, "unsupported_centroid"
        if abs(x - center_x) > self.max_displacement * w:
            return None, None, "displaced"

        # Measure span and fill separately so a gap between branches does not count as road.
        rows = near[ys[0]:ys[-1] + 1]
        min_rows = max(2, ceil(h * self.min_height))
        if len(rows) < min_rows:
            return None, None, "short"
        spans = w - rows.argmax(axis=1) - rows[:, ::-1].argmax(axis=1)
        if not self.min_width * w <= np.median(spans) <= self.max_width * w:
            return None, None, "width"
        if rows.sum() < self.min_row_fill * spans.sum():
            return None, None, "gaps"
        # Allow a curved or slightly off-axis corridor to cross a band around the optical axis.
        radius = ceil(w * self.center_half_width)
        axis = round(center_x)
        band = rows[:, max(0, axis - radius):axis + radius + 1]
        supported = (band.mean(axis=1) >= .25) & (rows.sum(axis=1) >= self.min_width * w)
        breaks = np.flatnonzero(~np.r_[False, supported, False])
        if np.diff(breaks).max() - 1 < min_rows:
            return None, None, "center_support"

        # An isolated tip or occlusion can collapse the span near the end of a region.
        # Require a persistent step inside a run of center-supported rows.
        block = max(1, round(h / 72))
        limit = self.max_width_jump * w
        if len(rows) >= 4 * block:
            windows = np.lib.stride_tricks.sliding_window_view
            valid = windows(supported, 4 * block).all(axis=1)
            widths = windows(spans, 4 * block)[valid]
            before, after = np.split(widths, 2, axis=1)
            jump = np.median(before[:, -block:], axis=1) - np.median(after[:, :block], axis=1)
            sustained = np.median(before, axis=1) - np.median(after, axis=1)
            if np.any((np.abs(jump) > limit) & (np.abs(sustained) > limit) & (jump * sustained > 0)):
                return None, None, "width_jump"
        return component, (x, y), None
