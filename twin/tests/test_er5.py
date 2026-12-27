import json
import unittest

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.postprocess.guidance import TransitionGuard


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.empty = np.zeros((360,640),np.uint8)
        self.road = np.ones_like(self.empty)
        self.ego = self.empty.copy()
        self.ego[210:340,220:420] = 1
        self.single = self.empty.copy()
        self.single[215:325,210] = 1
        self.pair = self.single.copy()
        self.pair[215:325,430] = 1
        self.engine = TrajectoryEngine(ema_alpha=.4, diagnostics=True, stable_promotion=True)

    def step(self, mask):
        result = self.engine.process_frame(self.road,mask,self.ego)
        json.dumps(result["diagnostics"],allow_nan=False)
        return result

    def test_single_needs_three_and_reuses_only_fresh_support(self):
        self.step(self.empty)
        self.assertTrue(self.step(self.single)["lane_deferred"])
        second = self.step(self.single)
        self.assertTrue(second["lane_deferred"])
        self.assertEqual(second["diagnostics"]["promotion"]["required"],3)
        self.assertEqual(self.step(self.single)["mode"],"LANE_GUIDANCE")
        self.assertEqual(self.step(self.empty)["mode"],"EGO_LANE_FALLBACK")
        self.assertTrue(self.step(self.single)["lane_deferred"])
        self.assertEqual(self.engine.process_frame(self.road,self.single,self.empty)["mode"],
                         "LANE_GUIDANCE")

    def test_width_change_restarts_confirmation(self):
        self.step(self.empty)
        self.step(self.pair)
        narrow = self.empty.copy()
        narrow[215:325,[245,395]] = 1
        out = self.step(narrow)
        self.assertEqual(out["diagnostics"]["promotion"]["restart"],"width")
        self.assertTrue(out["lane_deferred"])
        self.assertEqual(self.step(narrow)["mode"],"LANE_GUIDANCE")

    def test_side_change_and_reset(self):
        self.step(self.empty)
        self.step(self.single)
        self.assertEqual(self.step(self.pair)["diagnostics"]["promotion"]["restart"],"sides")
        self.engine.reset()
        self.assertEqual(self.step(self.single)["mode"],"LANE_GUIDANCE")

    def test_transition_restarts_have_reasons(self):
        guard = TransitionGuard(after_conflict=True)
        for mode, offset, reason in [("lane",.2,"first"), ("ego",.2,"mode"),
                                     ("ego",.6,"offset"), ("ego",.5,None),
                                     ("ego",.05,"offset"), ("ego",.1,"center_band"),
                                     ("ego",-.1,"direction")]:
            self.assertFalse(guard.accept(mode,offset))
            self.assertEqual(guard.restart, reason)

    def test_marginal_pair_requires_three(self):
        self.step(self.empty)
        narrow = self.empty.copy()
        narrow[215:325,[260,380]] = 1
        self.assertTrue(self.step(narrow)["lane_deferred"])
        self.assertTrue(self.step(narrow)["lane_deferred"])
        self.assertEqual(self.step(narrow)["mode"],"LANE_GUIDANCE")

    def test_diagnostics_observe_without_changing_decisions(self):
        plain = TrajectoryEngine(ema_alpha=.4,stable_promotion=True)
        for mask in [self.empty,self.single,self.single,self.pair,self.pair,self.empty]:
            observed = self.step(mask)
            trace = observed.pop("diagnostics")
            self.assertEqual(trace["final"],observed["mode"])
            expected = plain.process_frame(self.road,mask,self.ego)
            self.assertEqual(expected.keys(),observed.keys())
            for key in expected:
                np.testing.assert_equal(expected[key],observed[key])

    def test_legacy_confirmation_and_no_stale_proposal(self):
        self.engine = TrajectoryEngine(ema_alpha=.4,diagnostics=True)
        self.step(self.empty)
        self.step(self.single)
        self.assertEqual(self.step(self.single)["mode"],"LANE_GUIDANCE")
        blank = self.engine.process_frame(self.empty,self.empty,self.empty)
        self.assertIsNone(blank["lane_center_x"])
        self.assertNotIn("promotion",blank["diagnostics"])
        self.assertEqual([r["head"] for r in blank["diagnostics"]["regions"]],["ego","road"])
