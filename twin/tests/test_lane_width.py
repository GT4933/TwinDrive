"""Single-side recovery must be bounded, local and short lived."""
import unittest
import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine


class LaneWidthTests(unittest.TestCase):
    def setUp(self):
        self.engine = TrajectoryEngine(temporal=True)
        self.full = np.ones((360,640),np.uint8)
        # Near the bottom the left side lies beyond the nominal offset gate.
        self.pair = np.zeros_like(self.full)
        self.pair[285:340, [113, 438]] = 1
        self.single = self.pair.copy()
        self.single[:,438] = 0

    def test_matching_pair_recovers_for_only_five_frames(self):
        self.assertEqual(self.engine.process_frame(self.full,self.single)["lane_rejection"], "offset_limit")
        pair = self.engine.process_frame(self.full,self.pair)
        self.assertEqual(pair["width_source"],"paired")
        for _ in range(5):
            d = self.engine.process_frame(self.full,self.single)
            self.assertEqual(d["width_source"],"recent_pair")
            self.assertEqual(d["mode"],"LANE_GUIDANCE")
            self.assertLessEqual(d["offset_cm"],140.625)
        self.assertEqual(self.engine.process_frame(self.full,self.single)["mode"],"DRIVABLE_AREA_ONLY")

    def test_reset_drop_and_unrelated_frame_forget_width(self):
        for action in ("reset","blank","drift"):
            self.engine.process_frame(self.full,self.pair)
            if action=="reset":
                self.engine.reset()
            elif action=="blank":
                blank = np.zeros_like(self.full)
                self.engine.process_frame(blank,blank)
            else:
                self.engine.process_frame(self.full,np.roll(self.single,-36,axis=1))
            self.assertIsNone(self.engine._width_track)
        e = TrajectoryEngine()
        e.process_frame(self.full,self.pair)
        self.assertEqual(e.process_frame(self.full,self.single)["lane_rejection"],"offset_limit")

    def test_uncertain_and_extreme_widths_rejected(self):
        for values in (np.ones(11), np.full(15,np.nan), np.ones(15)*2,
                       np.array([.65,1.7]*9)):
            self.assertIsNone(self.engine._stable_ratio(values))

    def test_credible_fallback_cannot_be_displaced(self):
        area = np.zeros_like(self.full)
        area[220:350,200:440]=1
        self.assertFalse(self.engine._consistent_recovery((390,320,40),self.full,area))
        self.assertTrue(self.engine._consistent_recovery((320,320,40),self.full,area))

    def test_missing_edge_cannot_be_a_border_or_gap(self):
        fits = self.engine._boundaries(self.single,None)
        for right in (460,640):
            mask = np.zeros_like(self.full)
            mask[220:350,115:right]=1
            if right==460:
                mask[300:340,250:270]=0
            self.assertIsNone(self.engine._single_width(fits,self.full,mask))

    def test_retry_does_not_interrupt_continuing_video_fallback(self):
        area = np.zeros_like(self.full)
        area[220:350,200:440] = 1
        blank = np.zeros_like(area)
        previous = self.engine.process_frame(self.full, blank, area)
        self.assertEqual(previous["mode"], "EGO_LANE_FALLBACK")
        self.assertFalse(self.engine._consistent_recovery((320,320,40), self.full, area))
        self.engine.reset()
        self.assertTrue(self.engine._consistent_recovery((320,320,40), self.full, area))
