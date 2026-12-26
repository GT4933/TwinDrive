"""Tests for region-based guidance that do not require a checkpoint."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from twin.src.postprocess.fallback import FallbackPolicy
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.infer import HUDVisualizer


def region(left=240, right=400, top=220, bottom=340):
    mask = np.zeros((360, 640), np.uint8)
    mask[top:bottom, left:right] = 1
    return mask


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.engine = TrajectoryEngine(ema_alpha=.1)
        self.empty = np.zeros((360, 640), np.uint8)

    def process(self, road, ego=None):
        return self.engine.process_frame(road, self.empty, ego)

    def test_minimum_area_is_inclusive_and_scales_with_content(self):
        for scale in (1, 2):
            engine = TrajectoryEngine(image_shape=(640 // scale, 360 // scale))
            exact = region(272, 368, 240, 288)[::scale, ::scale].copy()
            empty = np.zeros_like(exact)
            self.assertEqual(engine.process_frame(exact, empty, exact)["mode"], "EGO_LANE_FALLBACK")
            exact[240 // scale, 272 // scale] = 0
            data = engine.process_frame(exact, empty, exact)
            self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
            self.assertEqual(data["fallback_rejections"]["ego"], "small_component")

    def test_components_cannot_pool_pixels_and_road_requires_its_own_check(self):
        pieces = region(260, 310, 250, 310) | region(330, 380, 250, 310)
        self.assertGreater(pieces.sum(), 4608)
        data = self.process(pieces, pieces)
        self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
        self.assertEqual(data["fallback_rejections"], dict(ego="small_component", road="small_component"))
        data = self.process(region(), pieces)
        self.assertEqual(data["mode"], "UNMARKED_CORRIDOR_FALLBACK")
        self.assertEqual(data["fallback_rejections"], dict(ego="small_component"))
        self.assertEqual(self.process(self.empty, region())["mode"], "NO_DETECTION")

    def test_geometry_rejections(self):
        ring = region()
        ring[255:300, 285:355] = 0
        split = region(170, 470)
        split[230:335, 190:285] = 0
        split[230:335, 355:450] = 0
        cases = {
            "width": np.ones_like(self.empty),
            "short": region(160, 480, 250, 272),
            "fragmented": region(170, 300) | region(350, 475),
            "gaps": split,
            "displaced": region(20, 175),
            "unsupported_centroid": ring,
            "center_support": region(175, 290),
            "width_jump": region(270, 370, 210, 265) | region(90, 550, 265, 340),
            "offset_limit": region(75, 340, 198, 230),
        }
        for reason, mask in cases.items():
            with self.subTest(reason=reason):
                data = self.process(mask, mask)
                self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
                self.assertEqual(data["fallback_rejections"], {"road": reason, "ego": reason})
                self.assertEqual(data["direction"], "UNKNOWN")
                for k in ("lane_center_x", "ref_y", "offset_cm", "left_x", "left_y", "right_x", "right_y"):
                    self.assertIsNone(data[k])

    def test_center_band_allows_mildly_off_axis_corridor(self):
        mask = region(190, 315)
        self.assertFalse(mask[:, 320].any())
        self.assertEqual(self.process(mask, mask)["mode"], "EGO_LANE_FALLBACK")
        strict = TrajectoryEngine(fallback_policy=FallbackPolicy(center_half_width=.002))
        self.assertEqual(strict.process_frame(mask, self.empty)["mode"], "DRIVABLE_AREA_ONLY")
        for bad in (0, float("nan"), 1.2):
            with self.assertRaises(ValueError):
                FallbackPolicy(min_area=bad)

    def test_width_check_distinguishes_a_tip_from_a_sustained_step(self):
        # A five-row widening at the lower edge lacks evidence on the far side of the step.
        tip = region(270, 370, 210, 310) | region(90, 550, 310, 315)
        self.assertEqual(self.process(tip, tip)["mode"], "EGO_LANE_FALLBACK")
        for split in range(260, 265):
            with self.subTest(split=split):
                jump = region(270, 370, 210, split) | region(90, 550, split, 340)
                self.assertEqual(self.process(jump, jump)["fallback_rejections"]["ego"], "width_jump")

    def test_near_mask_must_be_continuous_at_center(self):
        # Plenty of area, but only two separate 20-row bands reach the camera center.
        mask = region(180, 288, 210, 330)
        mask[225:245, 288:325] = 1
        mask[290:310, 288:325] = 1
        data = self.process(mask, mask)
        self.assertEqual(data["fallback_rejections"]["ego"], "center_support")
        self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")

    def test_abstention_hides_markers_keeps_overlay_and_clears_history(self):
        self.process(region(140, 340))
        self.assertIsNotNone(self.engine._ema_offset)
        road = np.ones_like(self.empty)
        data = self.process(road, road)
        self.assertIsNone(self.engine._ema_offset)
        self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
        with patch.object(cv2, "circle") as markers, patch.object(cv2, "line") as line:
            hud = HUDVisualizer().draw_hud(np.zeros((360, 640, 3), np.uint8), road, self.empty, data)
            self.assertGreater(hud[300, 300, 1], 0)
            markers.assert_not_called()
            line.assert_not_called()
        self.assertEqual(self.process(region())["lane_center_x"], 319.5)

    def test_smoothing_cannot_move_target_off_region_or_across_modes(self):
        self.process(region(120, 340))
        right = region(300, 520)
        self.assertEqual(self.process(right)["guidance_rejection"], "pending_transition")
        self.assertEqual(self.process(right)["guidance_rejection"], "pending_transition")
        self.assertAlmostEqual(self.process(right)["lane_center_x"], 409.5)
        # A large change needs confirmation and must never reuse the road centroid.
        self.assertEqual(self.process(region(100, 540), region())["mode"], "DRIVABLE_AREA_ONLY")
        self.assertAlmostEqual(self.process(region(100, 540), region())["lane_center_x"], 319.5)
        # Within the same mode, a supported smoothed target remains valid.
        result = self.process(region(100, 540), region(260, 420))
        self.assertAlmostEqual(result["lane_center_x"], 321.5)

    def test_lane_priority_is_unchanged(self):
        lines = region(200, 210, 195) | region(425, 435, 195)
        full = np.ones_like(lines)
        data = self.engine.process_frame(full, lines, full, lane_prob=lines.astype(np.float32))
        self.assertEqual(data["mode"], "LANE_GUIDANCE")
        self.assertEqual(data["fallback_rejections"], {})

