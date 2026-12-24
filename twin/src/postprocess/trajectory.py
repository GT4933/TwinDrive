import numpy as np
import cv2

from .fallback import FallbackPolicy

class TrajectoryEngine:
    """
    Processes raw binary segmentation masks into physical telemetry,
    trajectory polynomials, and mode-switching logic.
    """
    def __init__(self, image_shape=(640, 360), ema_alpha=0.0, *, fallback_policy=None):
        self.fallback_policy = fallback_policy if fallback_policy is not None else FallbackPolicy()
        self.W, self.H = image_shape[0], image_shape[1]
        self.cam_center_x = self.W // 2

        # Rough physical calibration: Assuming a standard lane is ~3.7 meters wide
        # and occupies ~250 pixels at the bottom edge of a 640x360 frame.
        # 370 cm / 250 px = ~1.5 cm/px
        self.cm_per_pixel = 1.5

        # Flat-road perspective: rows at the horizon have zero apparent width. ~40% down the frame is a typical
        # horizon for a dashcam (untuned); 125 px is half a lane at the bottom row (250 px lane, see above).
        self.horizon_y = 0.40 * self.H
        self.half_lane_px_bottom = 125

        # Temporal smoothing for video: weight of the newest frame in an exponential moving average.
        # 0 disables smoothing (independent images); ~0.3-0.5 suits 30 FPS video.
        self.ema_alpha = ema_alpha
        self.reset()

    def reset(self):
        """Forget smoothing state (call between unrelated images or video clips)."""
        self._ema_offset = None
        self._ema_mode = None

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

        # Default fallback payload
        traj_data = {
            "mode": "NO_DETECTION",
            "fallback_rejections": {},
            "left_x": None, "left_y": None,
            "right_x": None, "right_y": None,
            "lane_center_x": None, "ref_y": None,
            "offset_cm": None,
            "direction": "UNKNOWN"
        }

        # 1. ROI Mask: Ignore upper 50% of the image (sky, trees, powerlines). Starting just below the horizon
        #    also keeps neighbouring lane lines from merging into one blob where they converge.
        roi_mask = np.zeros_like(lane_mask)
        roi_mask[int(self.H * 0.50):, :] = 1
        clean_lanes = cv2.bitwise_and(lane_mask, lane_mask, mask=roi_mask)

        # A tall, narrow kernel (3x35) connects vertical dashes without bridging horizontal noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 35))
        clean_lanes = cv2.morphologyEx(clean_lanes, cv2.MORPH_CLOSE, kernel)

        # 2. Area Thresholding (Must be at least 0.4% of the image to be a real lane)
        min_pixels = int(self.H * self.W * 0.004)
        if np.count_nonzero(clean_lanes) < min_pixels:
            return self._fallback(drivable_mask, ego_mask, traj_data)

        # 3. Contour Extraction & Filtering
        contours, _ = cv2.findContours(clean_lanes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid_lines = []
        for cnt in contours:
            # Reject tiny noise artifacts
            if cv2.contourArea(cnt) < 100:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            # Reject horizontal lines (bumpers, crosswalks) by requiring vertical height
            if h < 30:
                continue
            # Reject blobs far wider than they are tall (crosswalk patches, painted road text); lane lines
            # seen in perspective can be ~3x wider than tall, so the limit is generous
            if w > 4 * h:
                continue

            valid_lines.append(cnt.reshape(-1, 2))

        if not valid_lines:
            return self._fallback(drivable_mask, ego_mask, traj_data)

        # 4. Pick the ego-lane boundaries: on each side, the line whose near (bottom) end is closest to
        #    the camera centre. Merging every line on a side would mix in the neighbouring lanes' markings.
        left_line, right_line = self._nearest_lines(valid_lines)

        # 5. Polynomial Curve Fitting (x as a function of y) through each line's row centres, only over the
        #    rows where it was seen (the bonnet usually hides the bottom of the frame, and extending a
        #    quadratic past its data swings it off-screen). Unconfident or badly fitting lines are dropped.
        fits = {}
        for side, line in (("left", left_line), ("right", right_line)):
            fit = self._fit_lane_line(line, clean_lanes, lane_prob)
            if fit is not None:
                fits[side] = fit

        # 6. Arbitration & Telemetry Calculation
        if fits:
            traj_data["mode"] = "LANE_GUIDANCE"
            for side, (poly, y_lo, y_hi) in fits.items():
                plot_y = np.linspace(y_lo, y_hi, num=20).astype(np.int32)
                traj_data[f"{side}_x"], traj_data[f"{side}_y"] = poly(plot_y).astype(np.int32), plot_y

            # Measure at the lowest row both lines actually reach (closest to the car without extrapolating)
            ref_y = min(y_hi for _, _, y_hi in fits.values())
            half_lane = self.half_lane_px_bottom * self._perspective_scale(ref_y)
            if len(fits) == 2:
                center_x = (fits["left"][0](ref_y) + fits["right"][0](ref_y)) / 2.0
            elif "left" in fits:
                # If only the left line is visible, the centre is half a lane (at this row's scale) to its right
                center_x = fits["left"][0](ref_y) + half_lane
            else:
                center_x = fits["right"][0](ref_y) - half_lane

            traj_data["lane_center_x"] = float(center_x)
            traj_data["ref_y"] = float(ref_y)
        else:
            return self._fallback(drivable_mask, ego_mask, traj_data)

        return self._smooth(traj_data)

    def _perspective_scale(self, y):
        """Apparent width at row y relative to the bottom row (flat road: width grows linearly below the horizon)."""
        return float(np.clip((y - self.horizon_y) / (self.H - 1 - self.horizon_y), 0.15, 1.0))

    def _fit_lane_line(self, contour, clean_lanes, lane_prob):
        """Fits one lane line from its pixels, or returns None if the model is unsure about it or it isn't line-shaped."""
        if contour is None:
            return None
        blob = np.zeros_like(clean_lanes)
        cv2.drawContours(blob, [contour.reshape(-1, 1, 2)], -1, 1, thickness=-1)
        blob &= clean_lanes
        ys, xs = np.nonzero(blob)
        if len(ys) == 0:
            return None
        if lane_prob is not None and float(lane_prob[ys, xs].mean()) < self.MIN_LINE_CONFIDENCE:
            return None
        # Fit through the centre of the line on each row: a contour outline has two x values per row,
        # which a function x(y) cannot follow and which bends the quadratic into hooks
        rows, inverse = np.unique(ys, return_inverse=True)
        centres = np.bincount(inverse, weights=xs) / np.bincount(inverse)
        return self._fit_points(centres, rows, self.MAX_FIT_RMS_PX)

    def _fit_points(self, xs, ys, max_rms):
        """
        Fits x = f(y) and returns (poly, y_lo, y_hi), or None when the points cover too few rows or no
        straight/quadratic curve follows them within max_rms pixels.
        """
        xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        if len(ys) < 5 or ys.max() - ys.min() < self.MIN_FIT_ROWS:
            return None
        # Short stretches cannot constrain curvature, so try a straight line first there
        degrees = (1, 2) if ys.max() - ys.min() < 80 else (2, 1)
        for degree in degrees:
            try:
                poly = np.poly1d(np.polyfit(ys, xs, degree))
            except np.linalg.LinAlgError:
                continue
            if np.sqrt(np.mean((poly(ys) - xs) ** 2)) <= max_rms:
                return poly, int(ys.min()), int(ys.max())
        return None

    def _nearest_lines(self, lines):
        """Returns (left, right): per side, the line whose bottom-most points lie closest to the camera centre."""
        best = {"left": (None, np.inf), "right": (None, np.inf)}
        for line in lines:
            bottom = line[line[:, 1] >= line[:, 1].max() - 10]   # points within 10 px of the line's lowest row
            near_x = float(bottom[:, 0].mean())
            side = "left" if near_x < self.cam_center_x else "right"
            dist = abs(near_x - self.cam_center_x)
            if dist < best[side][1]:
                best[side] = (line, dist)
        return best["left"][0], best["right"][0]

    def _set_offset(self, traj_data):
        """Lateral offset, direction and display clamp from traj_data['lane_center_x'] measured at traj_data['ref_y']."""
        center_x = traj_data["lane_center_x"]
        offset_px = center_x - self.cam_center_x
        # cm per pixel grows towards the horizon; the 1.5 cm/px calibration holds at the bottom row
        scale = self._perspective_scale(traj_data.get("ref_y", self.H - 1))
        # Calculate cm and strictly cap the maximum logical offset (~4.5 meters)
        traj_data["offset_cm"] = float(np.clip(abs(offset_px * self.cm_per_pixel / scale), 0.0, 450.0))
        # Deadzone of ~15 cm before declaring a side
        if traj_data["offset_cm"] > 15 and offset_px > 0:
            traj_data["direction"] = "RIGHT"
        elif traj_data["offset_cm"] > 15:
            traj_data["direction"] = "LEFT"
        else:
            traj_data["direction"] = "CENTER"
        traj_data["lane_center_x"] = float(np.clip(center_x, 0, self.W))
        return traj_data

    def _smooth(self, traj_data, component=None):
        """Exponential moving average of the lane-centre offset across video frames."""
        if self._ema_mode != traj_data["mode"]:
            self.reset()
            self._ema_mode = traj_data["mode"]
        a = self.ema_alpha
        if a > 0:
            # Smooth the centre expressed at the bottom-row scale, so frames measured at different rows mix fairly
            scale = self._perspective_scale(traj_data.get("ref_y", self.H - 1))
            offset_bottom = (traj_data["lane_center_x"] - self.cam_center_x) / scale
            if self._ema_offset is not None:
                blended = a * offset_bottom + (1 - a) * self._ema_offset
                # A previous frame must never move a validated target into a hole or outside the mask.
                if component is None or self._valid_target(self.cam_center_x + blended * scale,
                                                            traj_data["ref_y"], component):
                    offset_bottom = blended
            self._ema_offset = offset_bottom
            traj_data["lane_center_x"] = self.cam_center_x + offset_bottom * scale
        return self._set_offset(traj_data)

    def _valid_target(self, x, y, component):
        displacement = abs(x - self.cam_center_x)
        return (0 <= round(x) < self.W and component[round(y), round(x)]
                and displacement <= self.fallback_policy.max_displacement * self.W
                and displacement * self.cm_per_pixel / self._perspective_scale(y) < 450)

    def _fallback(self, drivable_mask, ego_mask, traj_data):
        """Validate each candidate independently. Keep segmentation visible on abstention."""
        if ego_mask is not None:
            ego_mask = (ego_mask > 0) & (drivable_mask > 0)
        for head, mask, mode in (("ego", ego_mask, "EGO_LANE_FALLBACK"),
                                 ("road", drivable_mask, "UNMARKED_CORRIDOR_FALLBACK")):
            if mask is None:
                continue
            component, center, reason = self.fallback_policy.select(mask)
            if reason is None and not self._valid_target(*center, component):
                reason = "offset_limit"
            if reason is not None:
                traj_data["fallback_rejections"][head] = reason
                continue
            traj_data.update(mode=mode, lane_center_x=center[0], ref_y=center[1])
            self._draw_region_edges(component, traj_data)
            return self._smooth(traj_data, component)

        self.reset()
        if np.any(drivable_mask):
            traj_data["mode"] = "DRIVABLE_AREA_ONLY"
        return traj_data

    def _draw_region_edges(self, region_mask, traj_data):
        """Fit HUD edges only for an accepted component."""
        left_pts = []
        right_pts = []
        start_y = int(self.H * 0.55)

        # Scan from the bottom of the screen upwards to find the edges of the region
        for y in range(self.H - 1, start_y, -5):
            row = region_mask[y, :]
            x_indices = np.where(row > 0)[0]

            if len(x_indices) > 10: # Require a minimum width to count as a valid surface
                # A region touching the image border continues off-screen, so that is not a real edge
                if x_indices[0] > 1:
                    left_pts.append([x_indices[0], y])      # Left-most pixel
                if x_indices[-1] < self.W - 2:
                    right_pts.append([x_indices[-1], y])    # Right-most pixel

        # 3. Fit each edge only over the rows where it was found, and only draw it if a curve follows it
        for side, pts in (("left", left_pts), ("right", right_pts)):
            if len(pts) < 5:
                continue
            pts = np.array(pts)
            fit = self._fit_points(pts[:, 0], pts[:, 1], max_rms=2 * self.MAX_FIT_RMS_PX)
            if fit is not None:
                poly, y_lo, y_hi = fit
                plot_y = np.linspace(y_lo, y_hi, num=20).astype(np.int32)
                traj_data[f"{side}_x"], traj_data[f"{side}_y"] = poly(plot_y).astype(np.int32), plot_y

