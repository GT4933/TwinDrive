"""V2 checks for matching, sparse denominators, domain isolation and coverage."""
import unittest
import numpy as np

from twin.src.evaluate_conditions import aggregate, summarize, verify_partitions
from twin.src.utils.condition_labels import bdd_labels
from twin.src.v2_predictions import counts


class Conditions(unittest.TestCase):
    def test_metadata(self):
        label = dict(name="a", attributes=dict(weather="undefined", timeofday="night", scene="highway"),
                     frames=[dict(timestamp=10000, objects=[
                         dict(category="car",box2d={},attributes=dict(occluded=True,truncated=False)),
                         dict(category="lane/crosswalk",attributes=dict(direction="vertical",style="solid"))])])
        fields, tags = bdd_labels(label, "a")
        self.assertEqual(fields["timeofday+weather"], "night / undefined")
        self.assertEqual(fields["occluded"], "any")
        self.assertEqual(fields["truncated"], "none")
        self.assertIn("category:lane/crosswalk",tags)
        self.assertIn("style:solid",tags)
        with self.assertRaises(ValueError):
            bdd_labels(label,"b")
        label["frames"][0]["objects"] = []
        self.assertEqual(bdd_labels(label,"a")[0]["occluded"], "no boxes")

    def test_void_and_missing_tasks(self):
        stats = counts(np.array([True,False,True]),np.array([1,0,255]))
        self.assertEqual(stats, dict(tp=1,tn=1,fp=0,fn=0,void=1))
        row = dict(road=stats,mode="EGO_LANE_FALLBACK",target=True,road_hit=None)
        r = summarize([row],"idd")
        self.assertEqual(r["void_targets"],1)
        self.assertIsNone(r["road_hit_rate"])
        self.assertEqual(r["outside_road"],0)
        self.assertNotIn("ego_hit_rate", r)
        self.assertNotIn("lane_iou",r)
        self.assertNotIn("coverage",summarize([row],"semantic"))

    def test_zero_denominator_and_abstention(self):
        empty = dict(tp=0,tn=3,fp=0,fn=0,void=0)
        row = dict(road=empty,lane=empty,ego=empty,mode="NO_DETECTION",
                   target=False,road_hit=None,ego_hit=None)
        r = summarize([row],"bdd")
        self.assertIsNone(r["ego_hit_rate"])
        self.assertIsNone(r["lane_iou"])
        self.assertEqual(r["empty_ego"],1)
        self.assertEqual(r["coverage"],0)
        self.assertEqual(r["ego_misses"],0)

    def test_pooled_paired_partitions(self):
        c = {i:dict(domain="semantic",group="one",fields={"all":"all","brightness":str(i)}) for i in (1,2)}
        a = {1:dict(road=dict(tp=1,tn=2,fp=0,fn=0,void=0)),
             2:dict(road=dict(tp=0,tn=0,fp=0,fn=3,void=0))}
        b = {**a, 2:dict(road=dict(tp=3,tn=0,fp=0,fn=0,void=0))}
        rows = list(aggregate(c,{"A":a,"LF2":b}))
        verify_partitions(rows)
        self.assertEqual(rows[0]["groups"],1)
        self.assertEqual(rows[0]["A_road_iou"],.25)
        self.assertEqual(rows[0]["delta_pp_road_iou"],75)
        with self.assertRaises(ValueError):
            verify_partitions(rows[:-1])
        del c[1]["fields"]["brightness"]
        with self.assertRaises(ValueError):
            list(aggregate(c,{"A":a,"LF2":b}))

