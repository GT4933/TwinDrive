"""Opt-in G5/G6 HUD measurements. Run python -B -m unittest twin.tests.guidance_validation."""
from collections import Counter
from pathlib import Path
import unittest

import cv2
import torch

from twin.tests.inference_regression import (
    CHECKPOINT_SHA, MANIFEST_SHA, REFERENCE, VAL, ObservedPipeline, digest,
)


class GuidanceValidation(unittest.TestCase):
    def test_lf2(self):
        path = Path(REFERENCE).parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth"
        self.assertEqual(digest(path), "b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7")
        self.check_hud(path, (106, 73, 64, 0, 310, 3))

    def test_reference(self):
        self.assertEqual(digest(REFERENCE), CHECKPOINT_SHA)
        self.check_hud(REFERENCE, (141, 86, 74, 1, 308, 1))

    def check_hud(self, weights, expected):
        self.assertEqual(digest(VAL.parent / "manifest.json"), MANIFEST_SHA)
        self.assertTrue(torch.cuda.is_available())
        torch.set_num_threads(1)
        pipeline = ObservedPipeline(weights_path=weights)
        self.assertTrue(pipeline.use_ego)
        counts = Counter()
        files = sorted((VAL / "images").glob("*.png"))
        self.assertEqual(len(files), 658)
        for path in files:
            image = cv2.imread(str(path))
            hud, data, _ = pipeline.process_image(image)
            self.assertEqual(hud.shape, image.shape)
            fitted = data["mode"] == "LANE_GUIDANCE"
            self.assertEqual(fitted, data["lane_rejection"] is None and data["guidance_rejection"] is None)
            counts["guidance"] += int(fitted)
            if data["offset_px"] is None:
                self.assertIsNone(data["offset_cm"])
                self.assertIn(data["mode"], ("DRIVABLE_AREA_ONLY", "NO_DETECTION"))
                self.assertIsNone(data["lane_center_x"])
                continue
            x, y = round(data["lane_center_x"]), round(data["ref_y"])
            self.assertTrue(pipeline.last.road_mask[y, x], path.name)
            self.assertAlmostEqual(data["offset_px"], data["lane_center_x"] - data["camera_center_x"])
            self.assertLessEqual(abs(data["offset_normalized"]), .75 if fitted else 1.5)
            if data["offset_cm"] is None:
                self.assertIn(data["offset_unavailable_reason"], ("unstable_pair", "region_edges", "region_centroid"))
            else:
                self.assertTrue(fitted)
                self.assertAlmostEqual(data["offset_cm"], abs(data["offset_px"]) * 375 / data["measurement_width_px"])
            if path.name.startswith("bdd100k_"):
                gt = cv2.imread(str(VAL / "masks_ego" / path.name), cv2.IMREAD_GRAYSCALE)
                hit = int(gt[y, x] > 0)
                counts["all_hits"] += hit
                if fitted:
                    counts["bdd"] += 1
                    counts["hits"] += hit
                    counts["empty"] += int(not gt.any())
                elif data["mode"] == "EGO_LANE_FALLBACK":
                    counts["empty_fallback"] += int(not gt.any())
        keys = ("guidance", "bdd", "hits", "empty", "all_hits", "empty_fallback")
        self.assertEqual(tuple(counts[key] for key in keys), expected)
