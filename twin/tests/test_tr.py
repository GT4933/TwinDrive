"""Video policy tests independent of trained weights."""
import unittest
import numpy as np

from twin.src.postprocess.guidance import TransitionGuard
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.utils.tr_review import review, spans


class TemporalRegression(unittest.TestCase):
    def setUp(self):
        self.e = TrajectoryEngine(ema_alpha=.4)
        self.blank = np.zeros((360,640),np.uint8)
        self.full = np.ones_like(self.blank)
        self.ego = self.blank.copy()
        self.ego[210:340,220:420] = 1
        self.lane = self.blank.copy()
        self.lane[215:325,[210,430]] = 1

    def test_short_gaps_remember_only_direction(self):
        for gaps in (1,2,3):
            g = TransitionGuard()
            self.assertTrue(g.accept("lane",-.25))
            for _ in range(gaps):
                g.miss()
            self.assertIsNone(g.last)
            self.assertEqual(g.accept("ego",.2),gaps==3)
            if gaps<=2:
                self.assertFalse(g.accept("ego",.2))
                self.assertTrue(g.accept("ego",.2))

    def test_centre_can_recover_immediately_after_missing_support(self):
        g = TransitionGuard()
        g.accept("lane",-.75)
        g.miss()
        self.assertTrue(g.accept("ego",.05))

    def test_confirmation_cannot_mix_sources_or_directions(self):
        g = TransitionGuard()
        g.accept("lane",-.18)
        for src,dx in [("lane",.16),("ego",.2),("ego",.01),("ego",.18),("ego",.2)]:
            self.assertFalse(g.accept(src,dx))
        self.assertTrue(g.accept("ego",.18))

    def test_fresh_ego_then_persistent_pair(self):
        self.e.process_frame(self.full,self.blank,self.ego)
        current = np.roll(self.ego,10,axis=1)
        first = self.e.process_frame(self.full,self.lane,current)
        self.assertTrue(first["lane_deferred"])
        self.assertEqual(first["mode"],"EGO_LANE_FALLBACK")
        self.assertAlmostEqual(first["lane_center_x"],323.5)
        self.assertIsNone(first["offset_cm"])
        self.assertIsNone(first["width_source"])
        self.assertEqual(self.e.process_frame(self.full,self.lane,current)["mode"],"LANE_GUIDANCE")

    def test_lost_ego_does_not_hold_old_target(self):
        self.e.process_frame(self.full,self.blank,self.ego)
        d = self.e.process_frame(self.full,self.lane,self.blank)
        self.assertEqual(d["mode"],"LANE_GUIDANCE")
        self.assertFalse(d["lane_deferred"])

    def test_broken_persistence_and_clip_reset(self):
        for _ in range(2):
            self.e.process_frame(self.full,self.blank,self.ego)
            self.assertTrue(self.e.process_frame(self.full,self.lane,self.ego)["lane_deferred"])
        self.e.reset()
        self.assertEqual(self.e.process_frame(self.full,self.lane,self.ego)["mode"],"LANE_GUIDANCE")

    def test_smoothing_cannot_cross_hole(self):
        support = self.full.copy()
        support[359,340] = 0
        def sample(x):
            return self.e._smooth(dict(mode="LANE_GUIDANCE",lane_center_x=x,ref_y=359),support)
        sample(320)
        result = sample(350)
        self.assertTrue(result["ema_blocked"])
        self.assertEqual(result["lane_center_x"],350)

    def test_legacy_guard_still_replays_two_frames(self):
        g = TransitionGuard(legacy=True)
        self.assertTrue(g.accept("ego",-.2))
        self.assertFalse(g.accept("lane",.2))
        self.assertTrue(g.accept("lane",.2))

    def test_review_separates_gaps_and_source_changes(self):
        lane = dict(mode="LANE_GUIDANCE",offset=.3,direction="RIGHT",veto=None)
        ego = dict(mode="EGO_LANE_FALLBACK",offset=-.3,direction="LEFT",veto=None)
        gap = dict(mode="DRIVABLE_AREA_ONLY",offset=None,direction="UNKNOWN",veto="pending_transition")
        out = review([lane,ego,gap],[ego,gap,lane])
        self.assertEqual((out["lost"],out["gained"],out["changed_side"]),(1,1,1))
        self.assertEqual((out["v3"]["source_changes"],out["tr"]["source_changes"]),(1,0))
        self.assertEqual(list(spans([True,True,False,True])),[(0,1),(3,3)])
