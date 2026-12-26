"""HC3–HC5 checks with known image geometry and synthetic lane markings."""
import unittest

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.utils.camera_geometry import CameraGeometry
from twin.src.utils.frame_geometry import FrameGeometry


class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.road = np.ones((360, 640), np.uint8)
        self.blank = np.zeros_like(self.road)

    def lane(self, *columns):
        mask = self.blank.copy()
        mask[270:340, list(columns)] = 1
        return mask

    def test_physical_width_cannot_steer_or_change_recovery(self):
        area = self.blank.copy()
        area[220:350, 200:440] = 1
        outputs = []
        for cm in (150, 600):
            engine = TrajectoryEngine(camera_geometry=CameraGeometry(nominal_lane_width_cm=cm))
            d = engine.process_frame(self.road, self.lane(210, 460))
            self.assertEqual(d["direction"], "RIGHT")
            self.assertEqual(d["offset_source"], "paired")
            self.assertAlmostEqual(d["measurement_width_px"], 250)
            self.assertAlmostEqual(d["offset_cm"], 15 * cm / 250)
            self.assertFalse(engine._consistent_recovery((340, 320, 40), self.road, area))
            outputs.append(d["offset_normalized"])
        self.assertEqual(outputs[0], outputs[1])

    def test_recent_pair_uses_projected_width(self):
        engine = TrajectoryEngine(temporal=True)
        pair = engine.process_frame(self.road, self.lane(113, 438))
        d = engine.process_frame(self.road, self.lane(113))
        self.assertEqual(d["offset_source"], "recent_pair")
        self.assertAlmostEqual(d["measurement_width_px"], pair["width_ratio"] * 250 * 195 / 215)
        self.assertAlmostEqual(d["offset_cm"], abs(d["offset_px"]) * 375 / d["measurement_width_px"])

    def test_region_centroids_keep_signed_pixel_guidance(self):
        road = self.blank.copy()
        road[215:, 190:410] = 1
        for ego, source in ((None, "road_centroid"), (road, "ego_centroid")):
            d = TrajectoryEngine().process_frame(road, self.blank, ego)
            self.assertEqual(d["offset_source"], source)
            self.assertEqual(d["offset_px"], -20.5)
            self.assertLess(d["offset_normalized"], 0)
            self.assertEqual(d["direction"], "LEFT")
            self.assertIsNone(d["offset_cm"])
            self.assertIsNone(d["measurement_width_px"])

    def test_unstable_pair_and_region_edges_have_no_metric_width(self):
        engine = TrajectoryEngine()
        d = engine.process_frame(self.road, self.lane(254, 386))
        self.assertEqual(d["offset_unavailable_reason"], "unstable_pair")
        self.assertIsNone(d["offset_cm"])
        for source in ("ego_edges", "road_edges"):
            payload = dict(width_source=source, offset_cm=None)
            engine._estimate_lane_offset(payload, {}, 320)
            self.assertEqual(payload["offset_unavailable_reason"], "region_edges")
            self.assertIsNone(payload["offset_cm"])

    def test_row_bounds_never_use_clamped_scale(self):
        engine = TrajectoryEngine(camera_geometry=CameraGeometry(min_measurement_scale=.95))
        d = engine.process_frame(self.road, self.lane(240))
        self.assertEqual(d["mode"], "LANE_GUIDANCE")
        self.assertEqual(d["offset_unavailable_reason"], "outside_measurement_region")
        self.assertIsNone(d["offset_cm"])
        self.assertIsNotNone(d["offset_px"])
        self.assertTrue(engine.geometry.measurable(359))
        for row in (-1, 144, 158, 360, np.nan):
            self.assertFalse(CameraGeometry().resolve(640, 360).measurable(row))
        for scale in (.14, 1.1, np.nan):
            with self.assertRaises(ValueError):
                CameraGeometry(min_measurement_scale=scale)

    def test_nominal_projection_and_source_scaling(self):
        engine = TrajectoryEngine()
        for row in (216, 270, 330, 359):
            dx = 20 * (row - 144) / 215
            d = dict(mode="LANE_GUIDANCE", width_source="nominal", lane_center_x=320+dx, ref_y=row)
            engine._set_offset(d)
            engine._estimate_lane_offset(d, {}, row)
            self.assertAlmostEqual(d["offset_cm"], 30)
            self.assertAlmostEqual(d["offset_normalized"], .16)
            geom = FrameGeometry((1280, 720), (640, 360), (0, 0, 0, 0), "letterbox")
            out = geom.source_trajectory(d)
            self.assertAlmostEqual(out["offset_px"], 2 * dx)
            self.assertAlmostEqual(out["measurement_width_px"], 2 * d["measurement_width_px"])
            self.assertEqual(out["offset_cm"], d["offset_cm"])
