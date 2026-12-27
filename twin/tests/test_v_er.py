import unittest

from twin.src.v_er_conditions import checked_policy
from twin.src.evaluate_conditions import aggregate,verify_partitions


class UpdatedValidation(unittest.TestCase):
    def setUp(self):
        self.tr = dict(mode="EGO_LANE_FALLBACK",x=5.4,y=10.,offset=.2,direction="RIGHT")
        self.frame = dict(road=dict(tp=1,tn=0,fp=0,fn=0,void=0),
                          mode=self.tr["mode"],x=5,y=10,target=True,road_hit=True)

    def test_reject_moved_or_stale(self):
        for candidate in (dict(self.tr,x=6),dict(self.tr,x=None)):
            with self.assertRaises(ValueError):
                checked_policy(self.frame,dict(tr=self.tr,er=candidate))

    def test_abstention_preserves_segmentation(self):
        candidate = dict(mode="DRIVABLE_AREA_ONLY",x=None,y=None,offset=None,direction="UNKNOWN")
        er = checked_policy(self.frame,dict(tr=self.tr,er=candidate))
        conditions = {"x":dict(group="g",domain="idd",fields={"all":"all"})}
        rows = list(aggregate(conditions,{"A":{"x":self.frame},"LR5":{"x":er}},("A","LR5")))
        verify_partitions(rows)
        self.assertEqual(rows[0]["delta_pp_coverage"],-100)
        self.assertEqual(rows[0]["delta_pp_road_iou"],0)
        self.assertIsNone(rows[0]["LR5_road_hit_rate"])
        self.assertTrue(self.frame["target"])
