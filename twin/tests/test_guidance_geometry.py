"""G5 and G6 checks on the unpadded model canvas."""
import unittest

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine


class GuidanceGeometryTests(unittest.TestCase):
    def setUp(self):
        self.engine = TrajectoryEngine()
        self.road = np.ones((360, 640), np.uint8)

    def process(self, *columns, ego=None):
        lane = np.zeros_like(self.road)
        lane[220:340, list(columns)] = 1
        return self.engine.process_frame(self.road, lane, ego)

    def test_mirrored_single_boundaries(self):
        left, right = self.process(240), self.process(400)
        self.assertEqual((left["direction"], right["direction"]), ("RIGHT", "LEFT"))
        self.assertAlmostEqual(left["offset_cm"], right["offset_cm"])
        self.assertLess(left["offset_cm"], 140.625)

    def test_single_boundary_rejections(self):
        self.assertEqual(self.process(100)["lane_rejection"], "offset_limit")
        self.assertEqual(self.process(315)["lane_rejection"], "wrong_side")
        lane = np.zeros_like(self.road)
        rows = np.arange(220, 340)
        lane[rows, rows - 100] = 1
        result = self.engine.process_frame(self.road, lane)
        self.assertEqual(result["lane_rejection"], "reversed_boundary")

    def test_narrow_and_wide_pairs_abstain_without_stale_edges(self):
        for pair in ((280, 360), (95, 545)):
            data = self.process(*pair)
            self.assertEqual(data["lane_rejection"], "implausible_width")
            self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
            for key in ("left_x", "right_x", "lane_center_x", "ref_y", "offset_cm"):
                self.assertIsNone(data[key])

    def test_crossing_inside_interval(self):
        rows = np.arange(220, 340)
        fits = {"left": (np.poly1d([-1.5, 720]), 220, 339, rows),
                "right": (np.poly1d([1.5, -80]), 220, 339, rows)}
        self.assertEqual(self.engine._lane_target(fits, self.road)[1], "crossing")

    def test_requires_shared_observations_and_uses_last_shared_row(self):
        lane = np.zeros_like(self.road)
        lane[220:290, 240] = 1
        lane[284:335, 400] = 1
        data = self.engine.process_frame(self.road, lane)
        self.assertEqual(data["lane_rejection"], "insufficient_overlap")
        lane[244:284, 400] = 1
        lane[275:300, 400] = 0
        data = self.engine.process_frame(self.road, lane)
        self.assertEqual(data["ref_y"], 274)

    def test_missing_road_and_isolated_target(self):
        self.road.fill(0)
        self.assertEqual(self.process(220, 420)["mode"], "NO_DETECTION")
        self.road[339, 320] = 1
        self.assertEqual(self.process(220, 420)["lane_rejection"], "insufficient_road")

    def test_rejected_lane_routes_to_valid_fallback(self):
        ego = np.zeros_like(self.road)
        ego[220:340, 250:390] = 1
        data = self.process(100, ego=ego)
        self.assertEqual(data["mode"], "EGO_LANE_FALLBACK")
        self.assertAlmostEqual(data["lane_center_x"], 319.5)

    def test_extreme_corridor_is_suppressed(self):
        self.road.fill(0)
        self.road[200:260, 90:340] = 1
        data = self.process()
        self.assertEqual(data["fallback_rejections"]["road"], "offset_limit")
        self.assertIsNone(data["offset_cm"])

    def test_smoothing_cannot_leave_corridor_or_land_in_a_hole(self):
        self.engine.ema_alpha = .1
        self.process(285)
        self.assertAlmostEqual(self.process(220, 420)["lane_center_x"], 320)
        self.engine.reset()
        self.process(200, 400)
        self.road[339, 302] = 0
        self.assertAlmostEqual(self.process(220, 420)["lane_center_x"], 320)

    def test_scaled_canvas_preserves_relative_width_and_offset(self):
        data = self.process(240)
        lane = np.zeros((360, 320), np.uint8)
        lane[220:340, 120] = 1
        scaled = TrajectoryEngine((320, 360)).process_frame(np.ones_like(lane), lane)
        self.assertAlmostEqual(scaled["offset_cm"], data["offset_cm"])
