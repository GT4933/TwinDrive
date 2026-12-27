import numpy as np
import cv2

from .fallback import FallbackPolicy, check_branch
from .guidance import TransitionGuard, in_center_band, supported_corridor
from ..utils.camera_geometry import CameraGeometry

class TrajectoryEngine:
    """
    Processes raw binary segmentation masks into physical telemetry,
    trajectory polynomials, and mode-switching logic.
    """
    def _corridor(self, road, x, y):
        return supported_corridor(road, x, y, center_x=self.cam_center_x)

    def __init__(self, image_shape=(640, 360), ema_alpha=0.0, *, fallback_policy=None, temporal=None,
                 camera_geometry=None, legacy_v3=False, diagnostics=False, stable_promotion=False,
                 reliable_guidance=False):
        self.legacy_v3 = legacy_v3
        self.diagnostics = diagnostics
        self._trace = None
        self.reliable_guidance = reliable_guidance and not legacy_v3
        self.stable_promotion = stable_promotion or self.reliable_guidance
        self.fallback_policy = fallback_policy if fallback_policy is not None else FallbackPolicy()
        self.W, self.H = image_shape[0], image_shape[1]
        self.camera_geometry = CameraGeometry() if camera_geometry is None else camera_geometry
        geometry = self.camera_geometry.resolve(self.W, self.H)
        self.geometry = geometry
        self.cam_center_x = geometry.center_x
        self.cm_per_pixel = geometry.cm_per_pixel
        self.horizon_y = geometry.horizon_y
        self.half_lane_px_bottom = geometry.half_lane_px_bottom

        # Temporal smoothing for video: weight of the newest frame in an exponential moving average.
        # 0 disables smoothing (independent images); ~0.3-0.5 suits 30 FPS video.
        self.ema_alpha = ema_alpha
        self.temporal = ema_alpha > 0 if temporal is None else temporal
        self.reset()

    def reset(self):
        """Forget smoothing state (call between unrelated images or video clips)."""
        self._ema_offset = None
        self._ema_mode = None
        self._transition = TransitionGuard(legacy=self.legacy_v3)
        self._lane_candidate = None
        self._width_track = None
        self._selections = None

    # A fitted boundary is only used (and drawn) when the model is confident about the line's pixels and the
    # curve actually follows them. Otherwise that side is treated as "not seen".
    MIN_LINE_CONFIDENCE = 0.7   # mean lane probability over the line's pixels
    MAX_FIT_RMS_PX = 6.0        # mean distance between the curve and the line's row centres
    MIN_FIT_ROWS = 30           # vertical extent a line must cover to be fitted

    def process_frame(self, drivable_mask, lane_mask, ego_mask=None, lane_prob=None):
        """
        Extracts lane boundaries and computes telemetry offsets.
        ego_mask (optional): the model's own-lane prediction, used for a tighter fallback corridor
        when no lane markings are found.
        lane_prob (optional): the lane head's per-pixel probabilities, used to keep only confident lines.
        """

        self._trace = dict(space="content", regions=[]) if self.diagnostics else None
        # Recovery, conflict checks and promotion can consult the same evidence.
        # Never retain a component or a reference to a caller's masks across frames.
        self._selections = {}
        try:
            result = self._process_frame(drivable_mask, lane_mask, ego_mask, lane_prob)
        finally:
            self._selections = None
        if self._trace is not None:
            self._trace.update(final=result["mode"], veto=result["guidance_rejection"],
                               lane_rejection=result["lane_rejection"], source=result["offset_source"])
            result["diagnostics"] = self._trace
        return result

    def _select(self, mask, *, ego=False):
        key = "ego" if ego else "road"
        if self._selections is None:
            return self.fallback_policy.select(mask, center_x=self.cam_center_x)
        if key not in self._selections:
            self._selections[key] = self.fallback_policy.select(mask, center_x=self.cam_center_x)
        return self._selections[key]

    def _process_frame(self, drivable_mask, lane_mask, ego_mask, lane_prob):
        # Default fallback payload
        traj_data = {
            "camera_center_x": self.cam_center_x,
            "calibration_status": "uncalibrated",
            "mode": "NO_DETECTION",
            "fallback_rejections": {},
            "guidance_rejection": None,
            "lane_deferred": False,
            "ema_blocked": False,
            "width_source": None,
            "width_ratio": None,
            "left_x": None, "left_y": None,
            "right_x": None, "right_y": None,
            "lane_center_x": None, "ref_y": None,
            "offset_cm": None,
            "offset_px": None, "offset_normalized": None,
            "offset_source": None, "measurement_width_px": None,
            "offset_unavailable_reason": "no_target",
            "direction": "UNKNOWN"
        }

        if self._width_track is not None:
            self._width_track["age"] += 1
            if self._width_track["age"] > 5:
                self._width_track = None
        prior_lane, self._lane_candidate = self._lane_candidate, None
        fits = self._boundaries(lane_mask, lane_prob)
        self._single_fit = len(fits) == 1
        if self._trace is not None:
            self._trace["fits"] = {side: [int(lo), int(hi), len(rows)]
                                   for side, (_, lo, hi, rows) in fits.items()}

        target, reason = self._lane_target(fits, drivable_mask)
        if len(fits) == 1:
            source, ratio = "nominal", 1.
            if reason in ("offset_limit", "unsupported_target", "insufficient_road"):
                estimate = self._single_width(fits, drivable_mask, ego_mask)
                if estimate is not None:
                    source, ratio = estimate
                    candidate, _ = self._lane_target(fits, drivable_mask, ratio)
                    if candidate and self._consistent_recovery(candidate, drivable_mask, ego_mask):
                        target, reason = candidate, None
            if target:
                traj_data.update(width_source=source, width_ratio=ratio)
        traj_data["lane_rejection"] = reason
        if target is None:
            return self._fallback(drivable_mask, ego_mask, traj_data, lane_mask)

        center, row, radius = target
        support, veto = self._corridor(drivable_mask, center, row)
        if veto:
            return self._withhold(traj_data, veto)
        if self._conflicting_region(drivable_mask, ego_mask, center, row):
            return self._withhold(traj_data, "corridor_conflict")
        if (self.temporal and not self.legacy_v3 and ego_mask is not None
                and self._ema_mode == "EGO_LANE_FALLBACK"):
            # Confirm promotion only while the incumbent is independently
            # supported on this frame. Never synthesize missing boundaries.
            offset = (center - self.cam_center_x) / self._perspective_scale(row) / self.half_lane_px_bottom
            sides = frozenset(fits)
            ratio = 4 * radius / self._nominal_width(row) if len(sides) == 2 else None
            candidate, ready = self._promotion(prior_lane, sides, offset, ratio, fits)
            if not ready:
                fresh, reason = self._region_target(drivable_mask, (ego_mask > 0) & (drivable_mask > 0))
                self._trace_region("incumbent_ego", fresh, reason)
                if fresh is not None:
                    self._lane_candidate = candidate
                    traj_data.update(lane_deferred=True, width_source=None, width_ratio=None)
                    return self._region_result(traj_data, "EGO_LANE_FALLBACK", fresh, lane_mask)
        traj_data.update(mode="LANE_GUIDANCE", lane_center_x=center, ref_y=float(row))
        for side, (poly, lo, hi, _) in fits.items():
            ys = np.linspace(lo, hi, num=20).astype(np.int32)
            traj_data[f"{side}_x"] = poly(ys).astype(np.int32)
            traj_data[f"{side}_y"] = ys
        result = self._smooth(traj_data, support, lane_radius=radius)
        if len(fits) == 2 and result["mode"] == "LANE_GUIDANCE":
            self._record_width(fits, row, result)
        if result["mode"] == "LANE_GUIDANCE":
            self._estimate_lane_offset(result, fits, row)
            if len(fits) == 2 and self._width_track is not None:
                # Keep image-space recovery independent of eligibility for cm.
                self._width_track["measurable"] = result["offset_cm"] is not None
        return result

    def _promotion(self, prior, sides, offset, ratio, fits):
        """Confirm only compatible consecutive proposals. Never retain a target."""
        restart = None
        if prior is None:
            restart = "first"
        elif prior[0] != sides:
            restart = "sides"
        elif abs(prior[1] - offset) > .25:
            restart = "offset"
        elif self.stable_promotion and ratio is not None and abs(prior[2] - ratio) > .25:
            restart = "width"
        count = 1 if restart else prior[3] + 1
        # Single edges rely on inferred width. Short overlap and widths near
        # the image-space limits merit another observation too.
        shared = (len(np.intersect1d(fits["left"][3], fits["right"][3], assume_unique=True))
                  if ratio is not None else 0)
        marginal = ratio is None or shared < self.MIN_FIT_ROWS or not .65 <= ratio <= 1.5
        required = 3 if self.stable_promotion and marginal else 2
        if not restart:
            required = max(required, prior[4])
        if self._trace is not None:
            self._trace["promotion"] = dict(count=count, required=required, restart=restart,
                                            shared=shared, offset=float(offset))
        return (sides, offset, ratio, count, required), count >= required

    def _trace_region(self, head, fresh, reason):
        if self._trace is not None:
            item = dict(head=head, rejection=reason)
            if fresh is not None:
                component, center, support = fresh
                item.update(center=center, area=int(component.sum()),
                            supported=int((component & support).sum()))
            self._trace["regions"].append(item)

    def _nominal_width(self, rows):
        return 2 * self.half_lane_px_bottom * self.geometry.perspective_scale(rows)

    @staticmethod
    def _stable_ratio(values):
        """Robust scale relative to nominal perspective, with bounded uncertainty."""
        if len(values) < 12 or not np.isfinite(values).all():
            return None
        ratio = float(np.median(values))
        if .65 <= ratio <= 1.75 and np.quantile(abs(values - ratio), .8) <= .15 * ratio:
            return ratio
        return None

    def _record_width(self, fits, row, result):
        left, right = fits["left"], fits["right"]
        shared = np.intersect1d(left[3], right[3], assume_unique=True)[-30:]
        widths = right[0](shared) - left[0](shared)
        ratio = self._stable_ratio(widths / self._nominal_width(shared))
        result.update(width_source="paired", width_ratio=ratio)
        self._width_track = None
        if self.temporal and ratio is not None:
            self._width_track = dict(age=0, ratio=ratio, row=row, left=left, right=right)

    def _single_width(self, fits, road, ego):
        """Retry only rejected single fits, without changing displacement limits."""
        side, (line, _, _, rows) = next(iter(fits.items()))
        track = self._width_track
        if track is not None:
            prior = track[side]
            shared = np.intersect1d(rows, prior[3], assume_unique=True)[-20:]
            if len(shared) >= 12 and abs(rows[-1] - track["row"]) <= .15 * self.H:
                drift = abs(line(shared) - prior[0](shared)) / self._nominal_width(shared)
                if np.quantile(drift, .8) <= .12:
                    return "recent_pair", track["ratio"]
            self._width_track = None

        # For independent images a bounded region can supply the missing edge.
        # Reject border truncation, multiple runs and a poor match to the visible line.
        mask = road if ego is None else (road > 0) & (ego > 0)
        component, point, reason = self._select(mask, ego=mask is not road)
        if reason or not self._valid_target(*point, component):
            return None
        rows = rows[-24:]
        pixels = component[rows]
        left = pixels.argmax(axis=1)
        right = self.W - 1 - pixels[:, ::-1].argmax(axis=1)
        widths = right - left
        nominal = self._nominal_width(rows)
        edge = left if side == "left" else right
        ok = ((left > 0) & (right < self.W - 1) & (left < self.cam_center_x)
              & (right > self.cam_center_x) & (pixels.sum(axis=1) == widths + 1)
              & (abs(edge - line(rows)) <= .20 * nominal))
        if not ok[-1] or ok.mean() < .70:
            return None
        # The marking may sit outside the predicted pavement by several pixels.
        # Measure from the observed marking to the opposite edge, not edge to edge.
        separation = right - line(rows) if side == "left" else line(rows) - left
        ratio = self._stable_ratio(separation[ok] / nominal[ok])
        if ratio is not None:
            return ("ego_edges" if ego is not None else "road_edges"), ratio
        return None

    def _consistent_recovery(self, candidate, road, ego):
        """A retry must not displace a credible fallback by more than the HUD dead zone."""
        x, y, _ = candidate
        offset = (x - self.cam_center_x) / self._perspective_scale(y)
        masks = [road] if ego is None else [(road > 0) & (ego > 0), road]
        for mask in masks:
            component, point, reason = self._select(mask, ego=mask is not road)
            if reason or not self._valid_target(*point, component):
                continue
            _, veto = self._corridor(road, *point)
            if veto:
                return False
            # A one-sided retry should not interrupt a continuing fallback
            # and reset its smoothing for a single frame.
            if self.temporal and self._ema_mode in (
                    "EGO_LANE_FALLBACK", "UNMARKED_CORRIDOR_FALLBACK"):
                return False
            current = (point[0] - self.cam_center_x) / self._perspective_scale(point[1])
            return in_center_band((offset - current) / self.half_lane_px_bottom)
        return True

    def _conflicting_region(self, road, ego, center, row):
        """Compare against an independently accepted fallback on the fitted row."""
        masks = [road] if ego is None else [(ego > 0) & (road > 0), road]
        half = self.half_lane_px_bottom * self._perspective_scale(row)
        for mask in masks:
            component, point, reason = self._select(mask, ego=mask is not road)
            if reason or not self._valid_target(*point, component):
                continue
            xs = np.flatnonzero(component[row])
            if len(xs) < .08 * self.W:
                continue
            other = float(xs.mean())
            if not component[row, round(other)]:
                continue
            return (abs(center - other) > 1.5 * half
                    and abs(center - self.cam_center_x) > .25 * half
                    and (center - self.cam_center_x) * (other - self.cam_center_x) < 0)
        return False

    def _withhold(self, data, reason, *, pending=False):
        """No stale telemetry, fitted edges or alternative fallback after a veto."""
        self._lane_candidate = None
        if pending or (self.temporal and not self.legacy_v3 and reason != "corridor_conflict"):
            self._ema_offset = self._ema_mode = None
            self._width_track = None
            if not pending:
                self._transition.miss()
        else:
            self.reset()
            if self.temporal and reason == "corridor_conflict":
                self._transition = TransitionGuard(after_conflict=True, legacy=self.legacy_v3)
        data.update(mode="DRIVABLE_AREA_ONLY", direction="UNKNOWN", guidance_rejection=reason,
                    offset_cm=None, ref_y=None, lane_center_x=None, width_source=None, width_ratio=None,
                    left_x=None, left_y=None, right_x=None, right_y=None)
        return data

    # These bounds are fractions of the estimated lane width, not camera calibration.
    MAX_OFFSET_HALF_WIDTHS = 0.75
    # The road fallback may describe a wider corridor than the ego lane.
    MAX_CORRIDOR_HALF_WIDTHS = 1.5
    MIN_SHARED_ROWS = 12

    def _lane_target(self, fits, road, width_ratio=1.):
        """Check the fitted corridor before publishing any boundary or telemetry."""
        if not fits:
            return None, "no_boundary"
        if len(fits) == 2:
            rows = np.intersect1d(fits["left"][3], fits["right"][3], assume_unique=True)
            if len(rows) < self.MIN_SHARED_ROWS:
                return None, "insufficient_overlap"
        else:
            rows = next(iter(fits.values()))[3]

        y = int(rows[-1])
        if getattr(self, "_trace", None) is not None:
            self._trace.update(fit_row=y, observed_rows=len(rows))
        if y < 0.60 * self.H:
            return None, "too_distant"
        half = self.half_lane_px_bottom * self._perspective_scale(y)
        # Evaluate across the interval, including gaps between observed dashes.
        interval = np.arange(max(f[1] for f in fits.values()), y + 1)
        xs = {}
        for side, (poly, lo, hi, _) in fits.items():
            curve = poly(np.arange(lo, hi + 1))
            if not np.isfinite(curve).all() or curve.min() < -0.5 or curve.max() >= self.W - 0.5:
                return None, "invalid_curve"
            xs[side] = poly(interval)
            sign = -1 if side == "left" else 1
            if sign * (xs[side][-1] - self.cam_center_x) < 0.12 * half:
                return None, "wrong_side"

        if len(fits) == 2:
            width = xs["right"] - xs["left"]
            end = min(f[2] for f in fits.values())
            tail = np.arange(y, end + 1)
            if getattr(self, "_trace", None) is not None:
                self._trace.update(pair_ratio=float(width[-1]/(2*half)),
                                   width_range=[float(width.min()), float(width.max())],
                                   proposed_x=float((xs["left"][-1]+xs["right"][-1])/2))
            if width.min() <= 0 or np.any(fits["right"][0](tail) <= fits["left"][0](tail)):
                return None, "crossing"
            if not 0.5 <= width[-1] / (2 * half) <= 1.75:
                return None, "implausible_width"
            if width.max() > 1.25 * width[-1] or width.min() < 0.15 * width[-1]:
                return None, "unstable_width"
            centers = (xs["left"] + xs["right"]) / 2
            radius = width[-1] / 4
        else:
            side = next(iter(fits))
            sign = -1 if side == "left" else 1
            line = xs[side]
            # Reject a lone marking that heads sharply towards the optical axis.
            if sign * (line[-1] - line[0]) < -0.35 * half:
                return None, "reversed_boundary"
            centers = line - sign * width_ratio * self._nominal_width(interval) / 2
            radius = half * width_ratio / 2

        center = float(centers[-1])
        if getattr(self, "_trace", None) is not None:
            self._trace.update(proposed_x=center, proposed_offset=float((center-self.cam_center_x)/half))
        if abs(center - self.cam_center_x) > self.MAX_OFFSET_HALF_WIDTHS * half:
            return None, "offset_limit"
        if not self._valid_target(center, y, road):
            return None, "unsupported_target"
        # Require a short stretch of road around the centre path, not an isolated pixel.
        near = interval[-self.MIN_FIT_ROWS:]
        path = centers[-len(near):]
        band = np.rint(path[:, None] + half * np.linspace(-.2, .2, 5)).astype(int)
        inside = (band >= 0) & (band < self.W)
        support = inside & (road[near[:, None], band.clip(0, self.W - 1)] > 0)
        if np.mean(support.sum(axis=1) >= 3) < .70:
            return None, "insufficient_road"
        return (center, y, float(radius)), None

    def _perspective_scale(self, y):
        """Apparent width at row y relative to the bottom row (flat road: width grows linearly below the horizon)."""
        return float(self.geometry.perspective_scale(y))

    # Pixel distances are in model content coordinates, before HUD mapping.
    MIN_FRAGMENT_ROWS = 6
    MAX_MISSING_ROWS = 34
    MIN_COVERAGE = 0.55
    MAX_ROW_WIDTH = 20
    MAX_SIDE_HALF_WIDTHS = 2.5

    def _fragments(self, mask, prob):
        """Measure only original pixels. A gap may link fragments but has no votes."""
        start = self.H // 2
        bottom = mask[start:]
        roi = bottom if bottom.dtype == np.uint8 else np.ascontiguousarray(bottom > 0, dtype=np.uint8)
        if not cv2.countNonZero(roi):
            return
        _, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        for idx in np.flatnonzero((heights >= self.MIN_FRAGMENT_ROWS) & (widths <= 4 * heights)) + 1:
            x, y, w, h, _ = stats[idx]
            dy, dx = np.nonzero(labels[y:y+h, x:x+w] == idx)
            counts = np.bincount(dy)
            if counts.max() > self.MAX_ROW_WIDTH and np.median(counts) > self.MAX_ROW_WIDTH:
                continue
            xs = x + np.bincount(dy, weights=dx) / counts
            ys = np.arange(start + y, start + y + h)
            # An 8-connected component has evidence on every intervening row.
            if prob is not None:
                confidence = prob[start + y + dy, x + dx].mean(dtype=np.float64)
                if not np.isfinite(confidence) or confidence < self.MIN_LINE_CONFIDENCE:
                    continue
            yield ys, xs

    @staticmethod
    def _slope(xs):
        # Average several samples at each end to reduce quantisation noise.
        n = min(4, len(xs) // 2)
        return (xs[-n:].mean() - xs[:n].mean()) / (len(xs) - n)

    def _chains(self, fragments):
        """Join mutually preferred, vertically disjoint dashes with compatible tangents."""
        above, below = {}, {}
        slopes = {}
        starts = np.array([rows[0] for rows, _ in fragments])
        for i, (ys, xs) in enumerate(fragments):
            steps = starts - ys[-1]
            candidates = np.flatnonzero((steps > 0) & (steps <= self.MAX_MISSING_ROWS + 1))
            if not len(candidates):
                continue
            end_slope = self._slope(xs[-16:])
            for j in candidates:
                step = steps[j]
                centres = fragments[j][1]
                dx = centres[0] - xs[-1]
                if j not in slopes:
                    slopes[j] = self._slope(centres[:16])
                error = max(abs(dx - step * end_slope), abs(dx - step * slopes[j]))
                if error > 4 + 0.22 * step or abs(end_slope - slopes[j]) > 0.65:
                    continue
                cost = error + 0.2 * step
                below[i] = min(below.get(i, (np.inf,)), (cost, j))
                above[j] = min(above.get(j, (np.inf,)), (cost, i))
        links = {i: j for i, (_, j) in below.items() if above[j][1] == i}
        for i in sorted(set(range(len(fragments))) - set(links.values())):
            chain = [fragments[i]]
            while i in links:
                i = links[i]
                chain.append(fragments[i])
            yield chain

    def _boundaries(self, mask, prob):
        """Validate before ranking so a rejected near fragment cannot hide a usable line."""
        best = {}
        fragments = list(self._fragments(mask, prob))
        for chain in self._chains(fragments):
            # Preserve standalone lines when a proposed join spoils the fit.
            candidates = [tuple(map(np.concatenate, zip(*chain)))] if len(chain) > 1 else []
            candidates.extend(chain)
            for index, (rows, centres) in enumerate(candidates):
                span = rows[-1] - rows[0] + 1
                if len(rows) < self.MIN_FIT_ROWS or len(rows) < self.MIN_COVERAGE * span:
                    continue
                near = float(np.median(centres[-10:]))
                side = "left" if near < self.cam_center_x else "right"
                # Compare apparent distances at a common scale. Prefer longer
                # support and penalize lines ending high in the image.
                distance = abs(near - self.cam_center_x) / self._perspective_scale(rows[-1])
                # An adjacent lane's outer marking is about three half-widths away.
                if distance > self.MAX_SIDE_HALF_WIDTHS * self.half_lane_px_bottom:
                    continue
                fit = self._fit_points(centres, rows, self.MAX_FIT_RMS_PX)
                if fit is None:
                    continue
                rank = (distance + self.H - rows[-1] - 0.5 * len(rows), -len(rows), near)
                if side not in best or rank < best[side][0]:
                    best[side] = rank, (*fit, rows)
                if index == 0 and len(chain) > 1:
                    break
        if len(best) == 2:
            first = max(fit[1] for _, fit in best.values())
            last = min(fit[2] for _, fit in best.values())
            if first > last:
                # No common measurement row. Keep the better supported candidate.
                side = min(best, key=lambda s: best[s][0])
                return {side: best[side][1]}
        return {side: value[1] for side, value in best.items()}

    def _fit_points(self, xs, ys, max_rms):
        """
        Fits x = f(y) and returns (poly, y_lo, y_hi), or None when the points cover too few rows or no
        straight/quadratic curve follows them within max_rms pixels.
        """
        xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        if len(ys) < 5:
            return None
        lo, hi = ys.min(), ys.max()
        if hi - lo < self.MIN_FIT_ROWS:
            return None
        # Short stretches cannot constrain curvature, so try a straight line first there
        degrees = (1, 2) if hi - lo < 80 else (2, 1)
        for degree in degrees:
            try:
                poly = np.poly1d(np.polyfit(ys, xs, degree))
            except np.linalg.LinAlgError:
                continue
            if np.sqrt(np.mean((poly(ys) - xs) ** 2)) <= max_rms:
                return poly, int(lo), int(hi)
        return None

    def _set_offset(self, traj_data):
        """Report only validated offsets at the measurement row."""
        center_x = traj_data["lane_center_x"]
        offset_px = center_x - self.cam_center_x
        scale = self._perspective_scale(traj_data.get("ref_y", self.H - 1))
        normalized = float(offset_px / scale / self.half_lane_px_bottom)
        direction = ("CENTER" if in_center_band(normalized)
                     else "RIGHT" if normalized > 0 else "LEFT")
        traj_data.update(offset_px=float(offset_px), offset_normalized=normalized, direction=direction)
        if traj_data["mode"] != "LANE_GUIDANCE":
            source = "ego_centroid" if traj_data["mode"] == "EGO_LANE_FALLBACK" else "road_centroid"
            traj_data.update(offset_source=source, offset_unavailable_reason="region_centroid")
        return traj_data

    def _estimate_lane_offset(self, data, fits, row):
        """Estimate the displayed target displacement only after guidance is final."""
        source = data["width_source"]
        data["offset_source"] = source
        if not self.geometry.measurable(row):
            data["offset_unavailable_reason"] = "outside_measurement_region"
            return
        nominal = float(self._nominal_width(row))
        if source == "paired":
            width = float(fits["right"][0](row) - fits["left"][0](row))
            ratio = data["width_ratio"]
            if ratio is None or abs(width / nominal - ratio) > .15 * ratio:
                data["offset_unavailable_reason"] = "unstable_pair"
                return
        elif source == "recent_pair":
            if self._width_track is None or not self._width_track.get("measurable", False):
                data["offset_unavailable_reason"] = "unmeasurable_prior_pair"
                return
            width = nominal * data["width_ratio"]
        elif source == "nominal":
            width = nominal
        else:
            # Mask edges can recover an image target but do not measure a lane.
            data["offset_unavailable_reason"] = "region_edges"
            return
        estimate = abs(data["offset_px"]) / width * self.camera_geometry.nominal_lane_width_cm
        if not np.isfinite(estimate):
            data["offset_unavailable_reason"] = "invalid_scale"
            return
        data.update(measurement_width_px=width, offset_cm=estimate, offset_unavailable_reason=None)

    def _smooth(self, traj_data, component, *, lane_radius=None, branch_check=None):
        """Exponential moving average of the lane-centre offset across video frames."""
        scale = self._perspective_scale(traj_data["ref_y"])
        offset_bottom = (traj_data["lane_center_x"] - self.cam_center_x) / scale
        proposal = offset_bottom / self.half_lane_px_bottom
        accepted = not self.temporal or self._transition.accept(
            traj_data["mode"], proposal, recover=self.reliable_guidance)
        if self.temporal and getattr(self, "_trace", None) is not None:
            self._trace["guard"] = dict(mode=traj_data["mode"], offset=float(proposal),
                                        accepted=accepted, restart=self._transition.restart,
                                        recovered=self._transition.recovered,
                                        required=self._transition.required,
                                        pending=self._transition.pending)
        if not accepted:
            return self._withhold(traj_data, "pending_transition", pending=True)
        if self._ema_mode != traj_data["mode"]:
            self._ema_offset = None
            self._ema_mode = traj_data["mode"]
        a = self.ema_alpha
        if a > 0:
            # Smooth the centre expressed at the bottom-row scale, so frames measured at different rows mix fairly
            if self._ema_offset is not None:
                blended = a * offset_bottom + (1 - a) * self._ema_offset
                # A previous frame must never move a validated target into a hole or outside the mask.
                candidate = self.cam_center_x + blended * scale
                within_lane = lane_radius is None or (
                    abs(candidate - traj_data["lane_center_x"]) <= lane_radius
                    and abs(blended) <= self.MAX_OFFSET_HALF_WIDTHS * self.half_lane_px_bottom
                )
                if within_lane and self._valid_target(candidate, traj_data["ref_y"], component):
                    lo, hi = sorted((round(candidate), round(traj_data["lane_center_x"])))
                    if self.legacy_v3 or (component[round(traj_data["ref_y"]), lo:hi+1].all()
                                          and (branch_check is None or not branch_check(
                                              (candidate,traj_data["ref_y"])))):
                        offset_bottom = blended
                        traj_data["lane_center_x"] = candidate
                    else:
                        traj_data["ema_blocked"] = True
            self._ema_offset = offset_bottom
        if self.temporal:
            # The next proposal must agree with what the HUD actually displayed.
            self._transition.last = (traj_data["mode"], offset_bottom / self.half_lane_px_bottom)
        return self._set_offset(traj_data)

    def _valid_target(self, x, y, component):
        displacement = abs(x - self.cam_center_x)
        return (np.isfinite(x) and np.isfinite(y)
                and 0 <= x <= self.W - 1 and 0 <= y <= self.H - 1 and component[round(y), round(x)]
                and displacement <= self.fallback_policy.max_displacement * self.W
                and displacement <= self.MAX_CORRIDOR_HALF_WIDTHS * self.half_lane_px_bottom
                * self._perspective_scale(y))

    def _region_target(self, road, mask):
        component, center, reason = self._select(mask, ego=mask is not road)
        if reason:
            return None, reason
        if not self._valid_target(*center, component):
            return None, "offset_limit"
        support, veto = self._corridor(road, *center)
        if veto:
            return None, veto
        return (component, center, support), None

    def _region_result(self, data, mode, fresh, lane):
        component, center, support = fresh
        valid = component & support
        if self.reliable_guidance:
            def check(point, *, initial=False):
                evidence = {} if self._trace is not None else None
                reason = check_branch(valid, lane, point, self.cam_center_x,
                                      self.half_lane_px_bottom*self._perspective_scale(point[1]),
                                      data["lane_rejection"], evidence, single=self._single_fit)
                if evidence is not None:
                    if initial or not reason:
                        self._trace.update(evidence)
                    else:
                        # Preserve the evidence for the raw target if EMA is vetoed.
                        self._trace["ema_rejection"] = reason
                return reason
            veto = check(center, initial=True)
            if veto:
                return self._withhold(data, veto)
        data.update(mode=mode, lane_center_x=center[0], ref_y=center[1])
        self._draw_region_edges(component, data)
        return self._smooth(data, valid, branch_check=check if self.reliable_guidance else None)

    def _fallback(self, drivable_mask, ego_mask, traj_data, lane):
        """Validate each candidate independently. Keep segmentation visible on abstention."""
        if ego_mask is not None:
            ego_mask = (ego_mask > 0) & (drivable_mask > 0)
        for head, mask, mode in (("ego", ego_mask, "EGO_LANE_FALLBACK"),
                                 ("road", drivable_mask, "UNMARKED_CORRIDOR_FALLBACK")):
            if mask is None:
                continue
            fresh, reason = self._region_target(drivable_mask, mask)
            self._trace_region(head, fresh, reason)
            if reason in ("disconnected_corridor", "narrow_target", "shallow_corridor"):
                return self._withhold(traj_data, reason)
            if reason is not None:
                traj_data["fallback_rejections"][head] = reason
                continue
            return self._region_result(traj_data, mode, fresh, lane)

        if self.temporal and not self.legacy_v3:
            self._withhold(traj_data, None)
            traj_data["mode"] = "NO_DETECTION"
        else:
            self.reset()
        if np.any(drivable_mask):
            traj_data["mode"] = "DRIVABLE_AREA_ONLY"
        return traj_data

    def _draw_region_edges(self, region_mask, traj_data):
        """Fit HUD edges only for an accepted component."""
        start_y = int(self.H * 0.55)
        rows = region_mask[-1:start_y:-5] > 0
        valid = np.count_nonzero(rows, axis=1) > 10
        if np.count_nonzero(valid) < 5:
            return
        ys = np.arange(self.H - 1, start_y, -5)[valid]
        pixels = rows[valid]
        left = pixels.argmax(axis=1)
        right = self.W - 1 - pixels[:, ::-1].argmax(axis=1)
        # Keep the original bottom-up fit order and ignore clipped edges.
        for side, xs, keep in (("left", left, left > 1), ("right", right, right < self.W - 2)):
            if np.count_nonzero(keep) < 5:
                continue
            fit = self._fit_points(xs[keep], ys[keep], max_rms=2 * self.MAX_FIT_RMS_PX)
            if fit is not None:
                poly, y_lo, y_hi = fit
                plot_y = np.linspace(y_lo, y_hi, num=20).astype(np.int32)
                traj_data[f"{side}_x"], traj_data[f"{side}_y"] = poly(plot_y).astype(np.int32), plot_y

