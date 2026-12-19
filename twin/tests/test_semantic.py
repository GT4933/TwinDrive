"""Check class-ID targets without creating a model or training run."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.src.train import TwinLiteLoss
from twin.src.utils.dataset import TwinLiteNetDataset
from twin.src.utils.metrics import BinarySegMetric
from twin.src.utils.split_data import YOLOP


class SemanticTests(unittest.TestCase):
    def test_idd_void_ignored_in_road_and_pseudo_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "idd_lite_10_frame.png"
            road = np.array([[255, 0, 128, 255]], np.uint8)
            pseudo = np.array([[255, 0, 255, 128]], np.uint8)
            blank = np.zeros_like(road)
            for folder, array in (("images", cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR)),
                                  ("masks_drivable", road), ("masks_lanes", blank),
                                  ("masks_ego", blank), (YOLOP, pseudo)):
                (root / folder).mkdir()
                self.assertTrue(cv2.imwrite(str(root / folder / name), array))
            val = TwinLiteNetDataset(root, image_size=(4, 1), is_train=False, with_ego=True)
            train = TwinLiteNetDataset(root, is_train=True, transform=val.transform, with_ego=True,
                                       pseudo_lanes=True, pseudo_dir_name=YOLOP, pseudo_weight=1.0)
            _, target, lanes, weight, ego = train[0]
            self.assertEqual(target.tolist(), [[1, 0, 255, 1]])
            self.assertTrue(torch.equal(val[0][1], target))
            self.assertEqual(lanes.tolist(), [[1, 0, 255, 255]])
            self.assertEqual(weight.item(), 1.0)
            self.assertTrue((ego == 255).all())
            metric = BinarySegMetric()
            metric.update(torch.tensor([[1, 0, 1, 1]]), target)
            self.assertEqual(metric.num_pixels(), 3)
            self.assertEqual(metric.miou(), 1.0)
            self.assertTrue(np.array_equal(cv2.imread(str(root / YOLOP / name), -1), pseudo))

    def test_road_only_loader_with_pseudo_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "masks_lanes_pseudo").mkdir()
            road = np.array([[255, 0, 128]], np.uint8)
            blank = np.zeros_like(road)
            for name, array in (("images", cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR)),
                                ("masks_drivable", road), ("masks_lanes", blank), ("masks_ego", blank)):
                (root / name).mkdir()
                self.assertTrue(cv2.imwrite(str(root / name / "bdd_semantic_x.png"), array))
            dataset = TwinLiteNetDataset(root, image_size=(3, 1), is_train=True, with_ego=True,
                                         pseudo_lanes=True)
            dataset.transform = TwinLiteNetDataset(root, image_size=(3, 1), is_train=False).transform
            _, road, lanes, weight, ego = dataset[0]
            self.assertEqual(road.tolist(), [[1, 0, 255]])
            self.assertTrue((lanes == 255).all() and (ego == 255).all())
            self.assertEqual(weight.item(), 0)

    def test_ignored_pixels_do_not_change_losses_or_metrics(self):
        criterion = TwinLiteLoss()
        logits = torch.zeros(2, 1, 1, 3)
        road = torch.tensor([[[1, 0, 255]], [[1, 0, 0]]])
        lines = torch.tensor([[[255, 255, 255]], [[1, 0, 1]]])
        weights = torch.tensor([0., 1.])
        expected = criterion(logits, logits, road, lines, weights, logits, lines)
        changed = logits.clone()
        changed[0, :, :, 2] = 100
        actual = criterion(changed, changed, road, lines, weights, changed, lines)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])
        single = criterion(logits[1:], logits[1:], road[1:], lines[1:], weights[1:], logits[1:], lines[1:])
        for name in ("lane", "ego"):
            torch.testing.assert_close(single[name], expected[name])
        metric = BinarySegMetric()
        metric.update(torch.tensor([1, 0, 1]), road[0, 0])
        self.assertEqual(metric.num_pixels(), 2)
        self.assertEqual(metric.miou(), 1.0)
