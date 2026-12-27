"""Spatial and temporal checks shared by fitted lanes and fallback corridors."""
import cv2
import numpy as np

# Signed fractions of the nominal half-lane width, shared with trajectory recovery.
CENTER_TOLERANCE = .08
# Subtracting the camera axis after projecting a target can introduce a few
# ulps of error. Treat the inclusive boundary consistently across rows.
NORMALIZED_EPSILON = 1e-12


def in_center_band(value):
    return abs(value) <= CENTER_TOLERANCE + NORMALIZED_EPSILON


def supported_corridor(road, x, y, *, center_x=None):
    """Return the connected road patch that supports this proposal, or a veto.

    Only lower-half support counts. Opening removes thin bridges across obstructions.
    A hood can truncate the road at the bottom, so use the observed centre run.
    """
    h, w = road.shape
    top = h // 2
    x, y = round(x), round(y)
    mask = np.ascontiguousarray(road[top:] > 0, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * (w // 80) + 1, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    _, labels = cv2.connectedComponents(opened, connectivity=8)
    idx = labels[y - top, x]
    if not idx:
        return None, "narrow_target"
    patch = labels == idx
    radius = max(1, round(.05 * w))
    axis = w // 2 if center_x is None else round(center_x)
    center = patch[:, max(0, axis - radius):axis + radius].mean(axis=1)
    supported = (center >= .30) & (patch.sum(axis=1) >= .08 * w)
    edges = np.flatnonzero(np.diff(np.r_[False, supported, False]))
    spans = edges[1::2] - edges[::2]
    minimum = max(1, round(h / 12))
    near = (edges[::2] <= y - top + minimum) & (edges[1::2] > y - top - minimum)
    if not np.any(near & (spans >= minimum)):
        return None, "disconnected_corridor"
    # A short, wide band appearing only low in the image can be a patch of
    # pavement below a stopped vehicle. Require depth commensurate with width.
    if supported.sum() < .15 * h:
        width = np.median(patch[supported].sum(axis=1))
        aspect = (width / w) / (supported.sum() / h)
        late = edges[0] + top >= h * 2 / 3
        if aspect > 5 or (late and aspect > 2.25):
            return None, "shallow_corridor"
    component = np.zeros_like(road, dtype=bool)
    component[top:] = patch
    return component, None


class TransitionGuard:
    """Confirm direction changes without ever returning a previous target."""

    def __init__(self, *, after_conflict=False, legacy=False):
        self.legacy = legacy
        self.gap_anchor = None
        self.misses = 0
        self.last = None
        self.pending = None
        self.required = 3 if after_conflict else 0

    def miss(self):
        """Only a comparison anchor survives up to two missing observations."""
        self.misses += 1
        if self.last is not None:
            self.gap_anchor = self.last
        self.last = self.pending = None
        self.required = 0
        if self.misses > 2:
            self.gap_anchor = None

    def accept(self, mode, offset, *, recover=False):
        # Offsets are signed fractions of the nominal half-lane width.
        self.restart = None
        self.recovered = False
        anchor = self.last or self.gap_anchor
        if anchor is not None:
            previous_mode, previous = anchor
            delta = abs(previous - offset)
            reversal = previous * offset < 0 and not in_center_band(previous) and not in_center_band(offset)
            if reversal and not self.legacy:
                self.required = 3
            elif self.last is not None and not self.required and (
                    reversal or delta > .75 or (mode != previous_mode and delta > .50)):
                self.required = 2
        if self.required:
            if self.pending is None:
                self.restart = "first"
            elif self.pending[0] != mode:
                self.restart = "mode"
            elif abs(self.pending[1] - offset) > .25:
                self.restart = "offset"
            elif self.pending[1] * offset < 0 and (self.legacy or not in_center_band(offset)):
                self.restart = "direction"
            elif not self.legacy and in_center_band(self.pending[1]) != in_center_band(offset):
                # Allow a small same-side move back into the dead zone on
                # two-frame jumps only. Reversal/conflict guards stay strict.
                if not (recover and self.required == 2 and in_center_band(offset)
                        and self.pending[1]*offset > 0
                        and abs(self.pending[1]-offset) <= CENTER_TOLERANCE/2):
                    self.restart = "center_band"
                else:
                    self.recovered = True
            if self.restart:
                self.pending = (mode, offset, 1)
            else:
                self.pending = (mode, offset, self.pending[2] + 1)
            if self.pending[2] < self.required:
                return False
            self.required = 0
        self.last = (mode, offset)
        self.gap_anchor = None
        self.misses = 0
        self.pending = None
        return True
