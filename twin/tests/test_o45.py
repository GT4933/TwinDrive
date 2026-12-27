"""Exact raster and frame-local trajectory regression cases."""
import unittest

import cv2
import numpy as np

from twin.src.infer import HUDVisualizer, TrajectoryEngine, draw_panel


def legacy_tints(frame, road, lane, ego, alpha):
    result = frame.copy()
    for mask, color, weight in ((road, (0,210,80), alpha), (ego, (200,90,0), .5),
                                (lane, (0,0,255), .75)):
        if mask is not None:
            tint = np.zeros_like(frame)
            tint[mask > 0] = color
            cv2.addWeighted(tint, weight, result, 1., 0, result)
    return result


class Rendering(unittest.TestCase):
    def test_tints_and_ownership(self):
        data = dict(mode="NO_DETECTION", left_x=None, left_y=None, right_x=None, right_y=None,
                    lane_center_x=None)
        rng = np.random.default_rng(45)
        for alpha in (.45, .25, .7, 0., 1.):
            hud = HUDVisualizer(alpha)
            previous = saved = None
            for h, w in ((360,640), (360,640), (241,513), (301,255)):
                frame = rng.integers(256, size=(h,w,3), dtype=np.uint8)
                frame[-1] = (np.arange(w) % 256)[:,None]
                original = frame.copy()
                road = rng.random((h,w)) > .35
                road[:17] = False
                road[:, :3] = False
                road[-1, 3:] = True
                lane = (rng.random((h,w)) > .9).astype(np.uint8)*255
                for ego in (None, road & (rng.random((h,w)) > .3)):
                    expected = legacy_tints(frame, road, lane, ego, alpha)
                    draw_panel(expected, data, 25.)
                    actual = hud.draw_hud(frame, road, lane, data, fps=25., ego_mask=ego)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(frame, original)
                    if previous is not None:
                        np.testing.assert_array_equal(previous, saved)
                    previous, saved = actual, actual.copy()

    def test_reused_input_cannot_carry_selection(self):
        engine = TrajectoryEngine(temporal=True, ema_alpha=.4, reliable_guidance=True)
        road = np.zeros((360,640), np.uint8)
        lane = road.copy()
        road[180:, 180:460] = 1
        self.assertEqual(engine.process_frame(road, lane, road)["mode"], "EGO_LANE_FALLBACK")
        road.fill(0)
        self.assertEqual(engine.process_frame(road, lane, road)["mode"], "NO_DETECTION")
        self.assertIsNone(engine._selections)

    def test_sparse_component_centroid(self):
        engine = TrajectoryEngine()
        mask = np.zeros((360,640), bool)
        mask[150:345, 200:402] = True
        mask[235:256, 210:230] = False
        mask[210:218, 550:559] = True
        component, center, reason = engine.fallback_policy.select(mask)
        self.assertIsNone(reason)
        y, x = np.nonzero(component[198:])
        self.assertEqual(center, (x.mean(), y.mean()+198))
