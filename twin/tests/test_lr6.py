"""Frozen LR4 rules and paired temporal aggregation."""
import unittest
from twin.tests.lr6_run import gates
from twin.src.lr6_compare import KEYS, report


class LR6Tests(unittest.TestCase):
    def test_strict_and_inclusive_limits(self):
        a = dict(score=.5,bdd_ll_iou=.2,bdd_ll_recall=.3,bdd_ll_precision=.3,
                 bdd_da_miou=.8,idd_da_miou=.9,bdd_ego_miou=.8,bdd_da_precision=.8)
        c = dict(a,bdd_ll_recall=.19)
        n = dict(a,score=.51,bdd_ll_iou=.21,bdd_ll_recall=.29,bdd_da_miou=.795)
        self.assertTrue(all(gates(a,c,n).values()))
        fail = gates(a,n,dict(n,score=.5,bdd_ll_iou=.2,bdd_da_precision=.78999))
        self.assertEqual({k for k,v in fail.items() if not v},
                         {"score","bdd_ll_iou","bdd_da_precision","intervention"})

    def test_clip_boundaries_and_pending(self):
        def clip(offsets):
            rows = []
            for x in offsets:
                d = dict(mode="LANE_GUIDANCE" if x else "DRIVABLE_AREA_ONLY",
                         direction=("LEFT" if x<0 else "RIGHT") if x else "UNKNOWN",
                         offset=x, veto=None if x else "pending_transition")
                rows.append(dict(production=d,no_ema=d,road_iou=None,lane_iou=None,ego_iou=None))
            return {k:dict(clip="demo",fps=25,frames=rows) for k in KEYS}
        out = report([clip([-.2,None,None,.3]),clip([-.1])])["LR5"]
        self.assertEqual(out["gap_reversals"],1)
        self.assertEqual(out["direct_reversals"],0)
        self.assertEqual(out["longest_pending"][0],2)
        self.assertEqual(out["pairs"],3)
