"""R1/R2 checks for contradictory targets, obstructions and clip boundaries."""
import unittest

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.engine = TrajectoryEngine(temporal=True)
        self.blank = np.zeros((360, 640), np.uint8)
        self.full = np.ones_like(self.blank)

    def check_hidden(self, result, reason):
        self.assertEqual(result["mode"], "DRIVABLE_AREA_ONLY")
        self.assertEqual(result["guidance_rejection"], reason)
        self.assertEqual(result["direction"], "UNKNOWN")
        for key in ("lane_center_x", "ref_y", "offset_cm", "left_x", "right_x", "left_y", "right_y"):
            self.assertIsNone(result[key])

    def test_flip_requires_persistence_even_without_smoothing(self):
        left = self.blank.copy()
        left[210:340, 140:340] = 1
        right = np.fliplr(left).copy()
        self.engine.process_frame(left, self.blank)
        for mask in (right, left, right, right):
            self.check_hidden(self.engine.process_frame(mask, self.blank), "pending_transition")
        self.assertEqual(self.engine.process_frame(right, self.blank)["direction"], "RIGHT")

    def test_conflict_needs_three_new_observations(self):
        # The left marking puts the target on the right. The ego component lies left.
        lane = self.blank.copy()
        lane[215:291, 290] = 1
        ego = self.blank.copy()
        ego[210:335, 90:350] = 1
        data = self.engine.process_frame(self.full, lane, ego)
        self.check_hidden(data, "corridor_conflict")
        for _ in range(2):
            self.check_hidden(self.engine.process_frame(self.full, lane), "pending_transition")
        self.assertEqual(self.engine.process_frame(self.full, lane)["mode"], "LANE_GUIDANCE")

    def test_reversal_compares_with_last_displayed_position(self):
        engine = TrajectoryEngine(ema_alpha=.1)
        # The raw position passes through centre, but the display still points left.
        for x in (170, 220):
            road = self.blank.copy()
            road[220:340, x:x+200] = 1
            self.assertEqual(engine.process_frame(road, self.blank)["direction"], "LEFT")
        road = self.blank.copy()
        road[220:340, 240:440] = 1
        self.check_hidden(engine.process_frame(road, self.blank), "pending_transition")
        self.check_hidden(engine.process_frame(road, self.blank), "pending_transition")
        self.assertEqual(engine.process_frame(road, self.blank)["direction"], "RIGHT")

    def test_reset_forgets_direction_but_short_blank_restarts_confirmation(self):
        for clear in ("reset", "blank"):
            masks = []
            for x in (130,300):
                a = self.blank.copy()
                a[210:330, x:x+210] = 1
                masks.append(a)
            self.engine.reset()
            for a in masks:
                data = self.engine.process_frame(a, self.blank)
            self.check_hidden(data, "pending_transition")
            if clear == "reset":
                self.engine.reset()
            else:
                data = self.engine.process_frame(self.blank, self.blank)
                self.assertEqual(data["mode"], "NO_DETECTION")
                for _ in range(2):
                    self.check_hidden(self.engine.process_frame(masks[1], self.blank), "pending_transition")
            self.assertEqual(self.engine.process_frame(masks[1], self.blank)["direction"], "RIGHT")

    def test_independent_images_have_no_history(self):
        engine = TrajectoryEngine()
        for x, expected in [(140,"LEFT"), (300,"RIGHT"), (140,"LEFT")]:
            road = self.blank.copy()
            road[210:340,x:x+200] = 1
            self.assertEqual(engine.process_frame(road, self.blank)["direction"], expected)

    def test_shallow_obstruction_vetoes_all_modes(self):
        road = self.blank.copy()
        road[280:325, 110:530] = 1
        lane = self.blank.copy()
        lane[280:325, 220] = 1
        for lines, ego in [(lane, road), (self.blank, road), (self.blank, None)]:
            self.check_hidden(self.engine.process_frame(road, lines, ego), "shallow_corridor")
        self.assertEqual(self.engine.process_frame(self.full, lane)["mode"], "LANE_GUIDANCE")

    def test_thin_bridge_does_not_connect_an_isolated_target(self):
        road = self.blank.copy()
        road[185:350, 150:230] = 1
        road[245:349, 360:455] = 1
        road[285, 229:360] = 1
        lane = self.blank.copy()
        lane[245:340, 288] = 1
        self.check_hidden(self.engine.process_frame(road, lane), "disconnected_corridor")

    def test_empty_area_resets_ema_after_veto(self):
        engine = TrajectoryEngine(ema_alpha=.4)
        road = self.blank.copy()
        road[210:335, 220:420] = 1
        engine.process_frame(road, self.blank)
        road[:292] = 0
        self.check_hidden(engine.process_frame(road, self.blank), "shallow_corridor")
        self.assertIsNone(engine._ema_offset)
