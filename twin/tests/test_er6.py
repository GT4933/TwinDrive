import unittest
import numpy as np
from twin.src.postprocess.fallback import check_branch
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.postprocess.guidance import TransitionGuard
from twin.src.utils.hud_status import guidance_status


class ERTests(unittest.TestCase):
    def setUp(self):
        self.road = np.ones((360,640),np.uint8)
        self.empty = np.zeros_like(self.road)
        self.ego = self.empty.copy()
        self.ego[200:310,220:420] = 1

    def check(self, x, y, rejection="no_boundary"):
        return check_branch(self.ego,self.empty,(x,y),320,70,rejection)

    def test_hood_and_curve(self):
        self.assertIsNone(self.check(320,255))
        for y in range(200,310):
            self.ego[y] = np.roll(self.ego[y],(310-y)//2)
        self.assertIsNone(self.check(350,255))

    def test_remote_bridge(self):
        self.ego[230:,270:300] = 0
        self.assertEqual(self.check(245,265),"unanchored_branch")

    def test_local_hole(self):
        self.ego[248:262,323:330] = 0
        self.assertEqual(self.check(320,255),"weak_local_support")

    def test_shallow_off_axis_wedge(self):
        self.ego[280:] = 0
        self.assertEqual(self.check(245,250),"truncated_branch")
        self.assertIsNone(self.check(320,250))

    def test_conflict_needs_combined_evidence(self):
        self.assertEqual(self.check(235,255,"unsupported_target"),"conflicting_branch")
        self.assertIsNone(self.check(235,255))

    def test_late_visibility_needs_one_sided_ambiguity(self):
        self.ego[:250] = 0
        self.assertIsNone(self.check(320,275,"unsupported_target"))
        reason = check_branch(self.ego,self.empty,(320,275),320,70,
                              "unsupported_target",single=True)
        self.assertEqual(reason,"conflicting_branch")

    def test_deferred_target_still_needs_local_support(self):
        engine = TrajectoryEngine(temporal=True,reliable_guidance=True)
        engine.process_frame(self.road,self.empty,self.ego)
        self.ego[246:263,323:330] = 0
        lane = self.empty.copy()
        lane[215:325,[210,430]] = 1
        d = engine.process_frame(self.road,lane,self.ego)
        self.assertTrue(d["lane_deferred"])
        self.assertEqual(d["guidance_rejection"],"weak_local_support")
        self.assertIsNone(d["lane_center_x"])
        self.assertIsNone(engine._lane_candidate)

    def test_local_failure_vetoes_road_only_fallback(self):
        engine = TrajectoryEngine(reliable_guidance=True)
        self.ego[246:263,323:330] = 0
        d = engine.process_frame(self.ego,self.empty,None)
        self.assertEqual(d["guidance_rejection"],"weak_local_support")
        self.assertIsNone(d["offset_px"])

    def test_veto_blocks_road_retry_and_clears_telemetry(self):
        engine = TrajectoryEngine(temporal=True,diagnostics=True,reliable_guidance=True)
        self.assertTrue(engine.stable_promotion)
        engine.process_frame(self.road,self.empty,self.ego)
        shifted = np.roll(self.ego,55,axis=1)
        lane = self.empty.copy()
        lane[245:266,345] = 1
        d = engine.process_frame(self.road,lane,shifted)
        self.assertEqual(d["guidance_rejection"],"separating_marking")
        self.assertEqual([r["head"] for r in d["diagnostics"]["regions"]],["ego"])
        self.assertEqual(d["direction"],"UNKNOWN")
        self.assertEqual(guidance_status(d)["offset_status"],"unavailable")
        for k in ("lane_center_x","ref_y","offset_normalized","offset_cm","left_x","right_x"):
            self.assertIsNone(d[k])

    def test_recovery_only_same_side_into_center_on_small_jump_confirmation(self):
        for recover,second,expected in [(False,.075,False),(True,.075,True),
                                        (True,-.075,False),(True,.01,False)]:
            g = TransitionGuard()
            self.assertTrue(g.accept("ego",.87))
            self.assertFalse(g.accept("ego",.10,recover=recover))
            self.assertEqual(g.accept("ego",second,recover=recover),expected)
        g = TransitionGuard()
        self.assertTrue(g.accept("ego",-.3))
        self.assertFalse(g.accept("ego",.1,recover=True))
        self.assertFalse(g.accept("ego",.075,recover=True))
        self.assertEqual(g.restart,"center_band")
        self.assertFalse(g.accept("ego",.075,recover=True))
        self.assertTrue(g.accept("ego",.075,recover=True))

    def test_alternating_sources_do_not_confirm(self):
        g = TransitionGuard()
        g.accept("ego",.87)
        for mode,value in [("ego",.10),("lane",.075),("ego",.075)]:
            self.assertFalse(g.accept(mode,value,recover=True))

    def test_vetoed_ema_does_not_replace_raw_target_evidence(self):
        engine = TrajectoryEngine(ema_alpha=.4,diagnostics=True,reliable_guidance=True)
        engine.process_frame(self.road,self.empty,np.roll(self.ego,40,axis=1))
        self.ego[246:263,347:356] = 0
        out = engine.process_frame(self.road,self.empty,self.ego)
        self.assertTrue(out["ema_blocked"])
        self.assertEqual(out["diagnostics"]["ema_rejection"],"weak_local_support")
        self.assertEqual(out["diagnostics"]["local_fill"],1.)
        self.assertAlmostEqual(out["lane_center_x"],out["diagnostics"]["regions"][0]["center"][0])
