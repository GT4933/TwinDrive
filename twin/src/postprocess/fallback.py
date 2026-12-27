"""Geometry checks for a region used as a substitute for fitted lane boundaries."""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


def check_branch(mask, lane, center, axis, half_width, rejection, trace=None, *, single=False):
    """Check the target and the branch leading back towards the camera.

    Mask is the intersection of the accepted component and opened road.
    Work in content pixels. Never require the last image row to be visible.
    """
    h, w = mask.shape
    x, y = map(round, center)
    axis = round(axis)
    r = max(1, round(w / 80))
    depth = max(3, round(h / 24))
    patch = mask[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
    fill = float(patch.mean())
    if trace is not None:
        trace["local_fill"] = fill
    if fill < .90:
        return "weak_local_support"

    # Restrict connectivity to the near field so a bridge above the
    # target cannot join two branches on opposite sides of an obstacle.
    top = max(0, y-r)
    opened = cv2.morphologyEx(mask[top:].astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((3,2*r+1),np.uint8))
    _, labels = cv2.connectedComponents(opened)
    idx = labels[y-top,x]
    if not idx:
        return "unanchored_branch"
    band = max(1, round(.04*w))
    central = slice(max(0,axis-band),axis+band+1)
    anchor = (labels[:,central] == idx).mean(axis=1) >= .25
    runs = np.flatnonzero(np.diff(np.r_[False,anchor,False])).reshape(-1,2)
    near = [(int(a+top),int(b+top)) for a,b in runs if b-a>=depth and a+top<=y+depth]
    if trace is not None:
        trace["anchor_runs"] = near
    if not near:
        return "unanchored_branch"

    # Strong contrary evidence is a veto, including for wider road retry.
    left, right = sorted((x,axis))
    strip = lane[max(0,y-depth):y+depth+1,left+r:right-r] if right-left>2*r else None
    if strip is not None and np.count_nonzero(strip.any(axis=1)) >= depth:
        return "separating_marking"
    displaced = abs(x-axis) / max(1.,half_width)
    wide = mask[y].sum() > 2.5 * half_width
    # Late onset alone is common on shaded bends with both boundaries visible.
    late_single = single and not mask[:round(2*h/3),central].any()
    if wide and rejection in ("unsupported_target","insufficient_road","wrong_side") and (
            displaced > 1. or late_single):
        return "conflicting_branch"
    # A short, off-axis wedge ending early can represent pavement beside
    # a close obstruction. Combine depth and lateral evidence.
    if near[-1][1] < .80*h and displaced > .65:
        a,b = sorted((x,axis))
        margin = max(1, round(.04*w))
        if not mask[y,max(0,a-margin):b+margin+1].all() or rejection=="offset_limit":
            return "truncated_branch"
    return None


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
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.view(np.uint8) if mask.dtype == np.bool_ else mask.astype(np.uint8, copy=False), connectivity=8)
        if count <= 1:
            return None, None, "empty"
        component = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        near = component[start:]
        area = np.count_nonzero(near)
        if area < ceil(self.min_area * w * h):
            return None, None, "small_component"
        if area < self.min_component_share * np.count_nonzero(mask[start:]):
            return None, None, "fragmented"

        # Same integer coordinate sums without materializing two arrays per pixel.
        moments = cv2.moments(near.view(np.uint8))
        x, y = moments["m10"] / area, moments["m01"] / area + start
        if not component[round(y), round(x)]:
            return None, None, "unsupported_centroid"
        if abs(x - center_x) > self.max_displacement * w:
            return None, None, "displaced"

        # Measure span and fill separately so a gap between branches does not count as road.
        counts = np.count_nonzero(near, axis=1)
        occupied = np.flatnonzero(counts)
        extent = slice(occupied[0], occupied[-1]+1)
        rows = near[extent]
        min_rows = max(2, ceil(h * self.min_height))
        if len(rows) < min_rows:
            return None, None, "short"
        spans = w - rows.argmax(axis=1) - rows[:, ::-1].argmax(axis=1)
        if not self.min_width * w <= np.median(spans) <= self.max_width * w:
            return None, None, "width"
        if area < self.min_row_fill * spans.sum():
            return None, None, "gaps"
        # Allow a curved or slightly off-axis corridor to cross a band around the optical axis.
        radius = ceil(w * self.center_half_width)
        axis = round(center_x)
        band = rows[:, max(0, axis - radius):axis + radius + 1]
        supported = (band.mean(axis=1) >= .25) & (counts[extent] >= self.min_width * w)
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
