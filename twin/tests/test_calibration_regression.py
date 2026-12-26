"""HC6 deterministic camera, projection and temporal regression tests."""
import unittest

import numpy as np

from twin.src.postprocess.guidance import TransitionGuard
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.utils.camera_geometry import CameraGeometry


class CalibrationRegression(unittest.TestCase):
    def setUp(self):
        self.road = np.ones((360, 640), np.uint8)
        self.blank = np.zeros_like(self.road)

    def lane(self, bottom, columns):
        lane = self.blank.copy()
        lane[285:bottom+1, columns] = 1
        return lane

    def test_exact_dead_zone_both_sides_and_all_near_rows(self):
        for width in (320, 640, 1280):
            engine = TrajectoryEngine((width, 360))
            for row in range(216, 360):
                for sign, direction in ((1, "RIGHT"), (-1, "LEFT")):
                    for delta, expected in ((0, "CENTER"), (-.001, "CENTER"), (.001, direction)):
                        dx = sign * (10 + delta) * width / 640 * (row - 144) / 215
                        data = engine._set_offset(dict(mode="LANE_GUIDANCE", ref_y=row,
                                                       lane_center_x=width/2+dx))
                        self.assertEqual(data["direction"], expected, (width, row, dx))

    def test_boundary_roundoff_does_not_create_reversal(self):
        guard = TransitionGuard()
        self.assertTrue(guard.accept("LANE_GUIDANCE", -.2))
        self.assertTrue(guard.accept("LANE_GUIDANCE", .08000000000000021))
        self.assertTrue(guard.accept("LANE_GUIDANCE", -.2))
        self.assertFalse(guard.accept("LANE_GUIDANCE", .08001))

    def test_temporal_recovery_requires_eligible_prior_for_cm(self):
        for minimum, eligible in ((.9, True), (.91, False)):
            engine = TrajectoryEngine(temporal=True, camera_geometry=CameraGeometry(min_measurement_scale=minimum))
            first = engine.process_frame(self.road, self.lane(339, [113, 438]))
            self.assertEqual(first["offset_cm"] is not None, eligible)
            for _ in range(5):
                d = engine.process_frame(self.road, self.lane(340, [113]))
                self.assertTrue(engine.geometry.measurable(d["ref_y"]))
                self.assertEqual(d["offset_source"], "recent_pair")
                self.assertEqual(d["offset_cm"] is not None, eligible)
                if not eligible:
                    self.assertEqual(d["offset_unavailable_reason"], "unmeasurable_prior_pair")
                    self.assertIsNone(d["measurement_width_px"])
                    self.assertIsNotNone(d["offset_normalized"])
            # A new valid observation can restore metric output immediately.
            restored = engine.process_frame(self.road, self.lane(340, [113, 438]))
            self.assertIsNotNone(restored["offset_cm"])
            self.assertIsNotNone(engine.process_frame(self.road, self.lane(340, [113]))["offset_cm"])

    def test_reset_and_blank_clear_temporal_calibration(self):
        engine = TrajectoryEngine(ema_alpha=.4)
        for blank in (True, False):
            engine.process_frame(self.road, self.lane(339, [113, 438]))
            self.assertIsNotNone(engine._width_track)
            if blank:
                d = engine.process_frame(self.blank, self.blank)
                for field in ("offset_cm", "offset_px", "offset_normalized", "measurement_width_px",
                              "width_ratio", "offset_source", "lane_center_x", "ref_y"):
                    self.assertIsNone(d[field])
            else:
                engine.reset()
            self.assertIsNone(engine._width_track)
            self.assertIsNone(engine._ema_offset)
            self.assertIsNone(engine._transition.last)
            self.assertIsNone(engine.process_frame(self.road, self.lane(339, [113]))["offset_cm"])

    def test_exact_measurement_boundary(self):
        for threshold, cutoff in ((.8, 316), (1., 359)):
            geometry = CameraGeometry(min_measurement_scale=threshold).resolve(640, 360)
            self.assertTrue(geometry.measurable(cutoff))
            self.assertFalse(geometry.measurable(cutoff-.001))
            self.assertFalse(geometry.measurable(359.001))
            self.assertFalse(geometry.measurable(float("inf")))

    def test_projected_paired_lane_width_and_position(self):
        # Flat synthetic view with a known 1/10-lane displacement. Use the
        # fitted width at the endpoint, independent of the nominal width.
        for horizon in (96, 144, 174):
            engine = TrajectoryEngine(camera_geometry=CameraGeometry(horizon_y=horizon,
                                                                      nominal_lane_width_cm=360))
            for bottom in (270, 320, 359):
                rows = np.arange(bottom-44, bottom+1)
                width = 300 * (rows-horizon)/(359-horizon)
                for sign in (-1, 1):
                    mask = self.blank.copy()
                    for side in (-.5, .5):
                        mask[rows, np.rint(320 + (side + sign*.1)*width).astype(int)] = 1
                    d = engine.process_frame(self.road, mask)
                    self.assertEqual(d["offset_source"], "paired")
                    self.assertAlmostEqual(d["measurement_width_px"], width[-1], delta=1)
                    self.assertAlmostEqual(d["offset_cm"], 36, delta=1)
                    self.assertEqual(np.sign(d["offset_px"]), sign)

    def test_no_clamped_projection_can_be_a_measurement(self):
        for h in (180, 360, 720):
            g = CameraGeometry().resolve(640, h)
            rows = np.arange(h)
            raw = (rows - .4*h) / (.6*h-1)
            np.testing.assert_allclose(g.perspective_scale(rows), np.maximum(raw, .15))
            np.testing.assert_array_equal([g.measurable(row) for row in rows], raw >= .15)
