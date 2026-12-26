"""Evidence and fragment selection tests on the model canvas."""
import unittest

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.engine = TrajectoryEngine()
        self.mask = np.zeros((360, 640), np.uint8)

    def process(self, prob=None):
        return self.engine.process_frame(np.ones_like(self.mask), self.mask, lane_prob=prob)

    def test_gap_has_no_confidence_or_geometry_votes(self):
        self.mask[240:260, 200] = 1
        self.mask[280:300, 200] = 1
        before = self.mask.copy()
        for background in (0., 1.):
            data = self.process(np.where(self.mask, .75, background))
            self.assertEqual(data["mode"], "LANE_GUIDANCE")
            self.assertEqual(data["left_y"][[0, -1]].tolist(), [240, 299])
            np.testing.assert_array_equal(before, self.mask)
        self.assertEqual(self.process(np.where(self.mask, .65, 1.))["mode"], "DRIVABLE_AREA_ONLY")

    def test_thin_and_thick_support(self):
        for width in (1, 2, 10):
            self.mask[220:320, 210:210+width] = 255
            self.assertEqual(self.process()["mode"], "LANE_GUIDANCE")

    def test_sparse_or_short_evidence(self):
        for step, length in ((30, 9), (42, 20), (50, 15)):
            self.mask.fill(0)
            for y in range(190, 331, step):
                self.mask[y:y+length, 211:215] = 1
            self.assertEqual(self.process()["mode"], "DRIVABLE_AREA_ONLY")

    def test_aligned_diagonal_dashes(self):
        for start in (220, 250, 280):
            rows = np.arange(start, start+18)
            self.mask[rows, 500-rows] = 1
        data = self.process()
        self.assertEqual(data["left_y"][[0, -1]].tolist(), [220, 297])
        np.testing.assert_allclose(data["left_x"] + data["left_y"], 500, atol=1)

    def test_unrelated_dashes_are_not_combined(self):
        self.mask[220:240, 210] = 1
        self.mask[250:270, 235] = 1
        self.assertEqual(self.process()["mode"], "DRIVABLE_AREA_ONLY")

    def test_invalid_nearer_line_does_not_shadow_valid_boundary(self):
        self.mask[210:330, [200, 260, 430]] = 1
        prob = self.mask.astype(float)
        for confidence in (.6, np.nan, .9):
            prob[:, 260] = confidence
            data = self.process(prob)
            np.testing.assert_allclose(data["left_x"], 260 if confidence > .7 else 200, atol=1)
            np.testing.assert_allclose(data["right_x"], 430, atol=1)

    def test_rejects_broad_patch_and_upper_half(self):
        self.mask[200:300, 100:160] = 1
        self.mask[:182, 250] = 1
        self.assertEqual(self.process()["mode"], "DRIVABLE_AREA_ONLY")

    def test_distant_outer_marking_is_not_an_ego_boundary(self):
        self.mask[185:260, 40] = 1
        self.assertEqual(self.process()["mode"], "DRIVABLE_AREA_ONLY")

    def test_disjoint_sides_cannot_force_extrapolation(self):
        self.mask[190:235, 260] = 1
        self.mask[260:340, 410] = 1
        data = self.process()
        self.assertIsNone(data["left_x"])
        self.assertEqual(data["ref_y"], 339)

    def test_long_gap_preserves_individually_valid_fragment(self):
        self.mask[220:232, 240] = 1
        self.mask[266:305, 240] = 1
        # 34 missing rows are allowed, but the combined coverage is adequate.
        self.assertEqual(self.process()["left_y"][0], 220)
        self.mask[266, 240] = 0
        self.assertEqual(self.process()["left_y"][0], 267)
