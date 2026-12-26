"""V1 leakage checks, paired statistics and named semantic validation."""
from pathlib import Path
import unittest

import numpy as np
import torch

from twin.src.utils.evaluation import evaluate_batches, evaluation_loader
from twin.src.utils.split_data import Sample
from twin.src.utils.semantic_evaluation import SemanticReport, paired
from twin.src.utils.v1_audit import intersections


class Frames(torch.utils.data.Dataset):
    filenames = ["bdd_semantic_1.png", "bdd_semantic_2.png", "bdd_semantic_3.png"]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        logits = torch.tensor([[[1., 1., 0., -1., 2.]]])
        road = torch.tensor([[1, 0, 1, 0, 255]])
        return (logits, road, torch.zeros_like(road), 0.), self.filenames[index]


class Echo(torch.nn.Module):
    def forward(self, x):
        return x, x, x


class V1(unittest.TestCase):
    def test_hidden_bdd_sequence_and_identity(self):
        hold = Sample("val_semantic", "bdd_semantic_x-a.png", Path("val/x-a.jpg"), Path("mask"))
        for name in ("x-a", "x-b"):
            train = Sample("train", f"bdd100k_{name}.png", Path(f"train/{name}.jpg"), Path("mask"), Path("lane"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                intersections([train, hold])
        self.assertEqual(intersections([hold])["train"]["group_key"], 0)

    def test_last_partial_batch_void_and_strict_threshold(self):
        device = torch.device("cpu")
        loader = evaluation_loader(Frames(), device, 2, 0)
        report = SemanticReport(Frames.filenames)
        _, shared = evaluate_batches(Echo(), loader, device, semantic_report=report)
        result = report.finish(shared)
        self.assertEqual(result["counts"], dict(tp=3, fp=3, tn=3, fn=3, void=3))
        self.assertEqual(result["metrics"]["f1"], .5)
        self.assertEqual(result["metrics"]["iou"], 1/3)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            report.finish(dict(shared, semantic_road_recall=0.))

    def test_bad_population(self):
        names = Frames.filenames
        for bad in ([], names + names, names + ["bdd100k_x.png"]):
            with self.assertRaises(ValueError):
                SemanticReport(bad)
        report = SemanticReport(names)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.finish({})
        pred = np.ones((1, 2), dtype=bool)
        for value in (128, 255):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                report.update(names[:1], pred, np.full((1, 2), value))
        report.update(names[:1], pred, np.ones((1, 2)))
        with self.assertRaisesRegex(ValueError, "repeated"):
            report.update(names[:1], pred, np.ones((1, 2)))

    def test_grouped_pairs_and_coverage(self):
        a = dict(tp=1, fn=1, fp=0, tn=1, void=1)
        b = dict(a, tp=2, fn=0)
        groups = {"x":"same", "y":"same"}
        data = paired({"x":a,"y":a}, {"x":b,"y":a}, groups)
        self.assertEqual(data["interval95_pp"], [25., 25.])
        self.assertEqual(data["groups"], 1)
        with self.assertRaisesRegex(ValueError, "coverage"):
            paired({"x":a}, {"x":dict(b, void=0)}, {"x":"one"})
        with self.assertRaisesRegex(ValueError, "populations"):
            paired({"x":a}, {"y":b}, {"x":"one"})

