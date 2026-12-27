"""LR1–LR3 diagnostics, including a non-default loss recipe."""
import unittest

import torch

from twin.src import diagnose_lanes
from src.models.twindrive_v2 import TwinDriveV2LaneFix
from src.utils.lane_probes import DEFAULT, loss_recipe
from src.utils.lane_research import density, group_paths, marking, summarize


class LaneResearchTests(unittest.TestCase):
    def test_density_boundary(self):
        self.assertEqual([density(n,230400) for n in (0,1,1152,1153)],
                         ["empty","sparse","sparse","regular"])
        for args in ((0,0),(-1,200),(201,200)):
            with self.assertRaises(ValueError):
                density(*args)

    def test_length_weighting_and_families(self):
        rows = [dict(name="a", category=c,length_px=n, covered_2px=h, covered_5px=h,
                     internal_gaps_5px=g) for c,n,h,g in [
                        ("single white",10,10,0),("double yellow",30,0,0),
                        ("road curb",20,12,1),("crosswalk",12,3,0)]]
        out = group_paths(rows,lambda r: marking(r["category"]))
        self.assertEqual(out["paint"]["coverage_2px"],.25)
        self.assertEqual(out["paint"]["unsupported_2px"],1)
        self.assertEqual(out["curb"]["internal_gaps_5px"],1)
        self.assertEqual(out["crosswalk"]["paths"],1)
        with self.assertRaises(ValueError):
            marking("unknown")

    def test_empty_and_mismatched_frames(self):
        row = dict(name="x",target_pixels=0,pixels=100,tp=0,fp=3,fn=0,tn=97,
                   pred_pixels=3,no_overlap_images=0,empty_predictions=0,
                   false_positive_images=1,target_hit_2px=0)
        probes = {"x":{term+"_"+side:0. for term in
                  ("current","pixel","overlap","bce","focal","tv90","tv70","dice")
                  for side in ("fg","bg")}}
        result, table = summarize([row],[],probes,DEFAULT)
        empty = result["density"]["empty"]
        self.assertEqual(empty["fp_per_image"],3)
        self.assertEqual(empty["false_activation_rate"],1)
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["loss"]["foreground_gradient_share"]["current"])
        self.assertEqual(table[0]["density"],"empty")
        for rows in ([],[row,row]):
            with self.assertRaises(ValueError):
                summarize(rows,[],probes,DEFAULT)

    def test_recipe_validation(self):
        for recipe in ({},dict(DEFAULT,lane_focal_gamma=float("nan")),
                       dict(DEFAULT,tversky_alpha=0,tversky_beta=0)):
            with self.assertRaises(ValueError):
                loss_recipe(recipe)

    def test_probes_use_checkpoint_settings_and_preserve_predictions(self):
        model = TwinDriveV2LaneFix().eval().requires_grad_(False)
        image = torch.rand(2,3,32,64)
        y = torch.zeros(2,32,64,dtype=torch.long)
        y[1,:,15] = 1
        weight = torch.ones(2)
        batch = image,y,y,weight,y
        recipe = loss_recipe(dict(DEFAULT,tversky_alpha=.7,tversky_beta=.3,
                                  lane_focal_gamma=0,lane_overlap_weight=.5))
        device = torch.device("cpu")
        baseline = list(diagnose_lanes.predictions(model,[batch[:4]],device))
        extended = list(diagnose_lanes.predictions(model,[batch],device,recipe))
        for (expected,_),(actual,_,loss) in zip(baseline,extended,strict=True):
            self.assertTrue((expected==actual).all())
            self.assertAlmostEqual(loss["current"],loss["bce"]+.5*loss["tv70"],places=5)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        y[0,0,0] = 255
        with self.assertRaises(ValueError):
            list(diagnose_lanes.predictions(model,[batch],device,recipe))
