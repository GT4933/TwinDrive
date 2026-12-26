import unittest
import numpy as np

from twin.src.utils.temporal_metrics import compare, episodes, summarize
from twin.src.postprocess.trajectory import TrajectoryEngine


def clip(offsets):
    rows = []
    for i,x in enumerate(offsets):
        data = dict(mode="LANE_GUIDANCE" if x is not None else "DRIVABLE_AREA_ONLY",
                    direction="UNKNOWN" if x is None else "RIGHT" if x>0 else "LEFT",
                    offset=x,veto=None)
        rows.append(dict(frame=i,production=data,no_ema=data.copy(),road_iou=1.,ego_iou=None,lane_iou=.25))
    return dict(frames=rows,fps=25.)


class TemporalTests(unittest.TestCase):
    def test_censoring_and_gap_reversal(self):
        c = clip([None,.1,None,None,-.1,None])
        gaps = list(episodes(c["frames"],25,"production"))
        self.assertEqual([g["kind"] for g in gaps],["leading","internal","trailing"])
        s = summarize([c])
        self.assertEqual((s["gap_reversals"],s["direct_reversals"]),(1,0))
        self.assertEqual(s["median_gap_ms"],80)
        self.assertIsNone(s["p95_step"])

    def test_no_cross_clip_pairs(self):
        s = summarize([clip([.2]),clip([-.2]),clip([None,None])])
        self.assertEqual(s["pairs"],1)
        self.assertEqual(s["changes"],0)
        self.assertEqual(s["gap_types"],{"whole":1})
        self.assertIsNone(s["median_gap_ms"])
        self.assertIsNone(s["mask_pairs"]["ego"]["median_iou"])

    def test_matched_step_and_comparison(self):
        c = clip([.1,.2,None,.1])
        c["frames"][1]["no_ema"]["offset"]=.5
        s = summarize([c])
        self.assertAlmostEqual(s["matched_p95"],.1)
        self.assertAlmostEqual(s["matched_no_ema_p95"],.4)
        self.assertEqual(s["one_frame_switchbacks"],1)
        p = compare([(c,clip([-.1,.1,.1,.1]))])
        self.assertEqual((p["opposite"],p["both_active"],p["one_target_only"]),(1,3,1))

    def test_controlled_smoothing_response(self):
        # A supported normalized step of 0.2, at the bottom row, within the guard.
        for alpha,expected in ((.4,5),(0.,1)):
            engine = TrajectoryEngine(ema_alpha=alpha,temporal=True)
            road = np.ones((360,640),np.uint8)
            samples = []
            for x in [320]+[345]*8:
                target = dict(mode="LANE_GUIDANCE",lane_center_x=x,ref_y=359)
                samples.append(engine._smooth(target,road)["offset_normalized"])
            first = next(i for i,v in enumerate(samples) if v>=.9*samples[-1] and v>=.18)
            self.assertEqual(first,expected)
            engine.reset()
            self.assertAlmostEqual(engine._smooth(dict(mode="LANE_GUIDANCE",lane_center_x=345,ref_y=359),
                                                   road)["offset_normalized"],samples[1] if not alpha else .2,places=2)

