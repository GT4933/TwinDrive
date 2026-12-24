"""Independent evaluation checks with synthetic logits and tiny temporary datasets."""
import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_pipeline
from twin.src import train as tr
from twin.src import evaluate as ev
from src.utils.evaluation import base_binary, evaluate_batches, evaluation_loader
import cv2
import numpy as np
import torch


CPU = torch.device("cpu")


class Echo(torch.nn.Module):
    def forward(self, images):
        self.observed = (self.training, torch.is_grad_enabled(), torch.is_autocast_enabled("cpu"), images.dtype)
        return images, images, images


def batch():
    x = torch.tensor([[[[1., 1., -1., 0., 1., -1.]]]]).repeat(2, 1, 1, 1)
    road = torch.tensor([[[1, 0, 0, 1, 1, 0]], [[1, 1, 0, 1, 255, 1]]])
    lanes = torch.tensor([[[1, 0, 0, 0, 0, 0]], [[255] * 6]])
    ego = torch.tensor([[[1, 1, 0, 0, 1, 0]], [[255] * 6]])
    return x, road, lanes, torch.tensor([1., 0.]), ego


def weighting():
    return tr.TaskWeighting(["drivable", "lane", "ego"])


class EvaluationTests(unittest.TestCase):
    def test_exact_domain_counts_threshold_and_fp32(self):
        # The fourth logit is exactly zero. Its sigmoid equals the threshold and predicts background.
        model = Echo()
        with torch.amp.autocast("cpu"):
            loss, metrics = tr.validate(model, [batch()], tr.TwinLiteLoss(), weighting(), CPU)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
        self.assertEqual(model.observed, (False, False, False, torch.float32))
        self.assertTrue(math.isfinite(loss))
        expected = {
            "bdd_da_miou": .5, "bdd_da_iou": .5, "bdd_da_precision": 2/3,
            "bdd_da_recall": 2/3, "bdd_da_pixel_accuracy": 4/6,
            "idd_da_miou": 5/12, "idd_da_iou": .5, "idd_da_precision": 1.,
            "idd_da_recall": .5, "idd_da_pixel_accuracy": .6,
            "bdd_ll_iou": 1/3, "bdd_ll_precision": 1/3, "bdd_ll_recall": 1.,
            "bdd_ego_iou": 1., "bdd_ego_miou": 1.,
        }
        _, standalone = evaluate_batches(Echo(), [batch()], CPU)
        self.assertEqual(standalone, {k: metrics[k] for k in expected})
        for name, value in expected.items():
            self.assertAlmostEqual(standalone[name], value, msg=name)
        self.assertAlmostEqual(tr.selection_score(metrics), 5/12)
        self.assertEqual(metrics["val_idd_drivable_pixels"], 5)
        self.assertEqual(metrics["val_lane_pixels"], 6)

    def test_semantic_is_road_only_and_cannot_select_checkpoints(self):
        dataset = torch.utils.data.TensorDataset(*batch())
        dataset.filenames = ["bdd_semantic_a.png", "bdd_semantic_b.png"]
        loader = evaluation_loader(dataset, CPU, 1, 0)
        _, metrics = evaluate_batches(Echo(), loader, CPU)
        self.assertEqual(set(metrics), {"semantic_road_" + k for k in
                         ("iou", "miou", "precision", "recall", "pixel_accuracy")})
        self.assertEqual(metrics["semantic_road_precision"], 4/5)
        self.assertEqual(metrics["semantic_road_recall"], 4/7)
        with self.assertRaisesRegex(ValueError, "holdout"):
            tr.validate(Echo(), loader, tr.TwinLiteLoss(), weighting(), CPU)
        dataset.filenames[1] = "idd_lite_b.png"
        with self.assertRaisesRegex(ValueError, "separately"):
            evaluate_batches(Echo(), loader, CPU)

    def test_base_two_class_logits_and_no_ego(self):
        class Base(torch.nn.Module):
            def forward(self, x):
                logits = torch.cat([torch.zeros_like(x), x], dim=1)
                return logits, logits
        _, expected = evaluate_batches(Echo(), [batch()[:4]], CPU)
        _, base = evaluate_batches(Base(), [batch()[:4]], CPU, to_binary=base_binary)
        self.assertEqual(base, expected)
        self.assertNotIn("bdd_ego_miou", base)

    def test_invalid_inputs_and_nonfinite_logits(self):
        bad = batch()
        bad[0][0, 0, 0, 1] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "batch 1"):
            evaluate_batches(Echo(), [bad], CPU)
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate_batches(Echo(), [], CPU)
        with self.assertRaisesRegex(ValueError, "threshold"):
            evaluate_batches(Echo(), [batch()], CPU, threshold=1.1)
        for bs, workers in [(0, 0), (1, -1)]:
            with self.assertRaises(ValueError):
                evaluation_loader([], CPU, bs, workers)

    def test_standalone_and_trainer_read_identical_resized_rgb_and_masks(self):
        class RGBHeads(torch.nn.Module):
            def forward(self, x):
                self.seen = x.clone()
                return x.split(1, dim=1)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mask = np.array([[0, 255, 0], [255, 0, 255]], np.uint8)
            bgr = np.stack((mask, mask, 255-mask), axis=-1)
            for directory in ("images", "masks_drivable", "masks_lanes", "masks_ego"):
                path = root / directory
                path.mkdir()
                for filename in ("bdd_1.png", "idd_lite_2.png"):
                    self.assertTrue(cv2.imwrite(str(path / filename), bgr if directory == "images" else mask))
            dataset = tr.TwinLiteNetDataset(root, is_train=False, with_ego=True)
            loader = evaluation_loader(dataset, CPU, 2, 0)
            trainer, standalone = RGBHeads(), RGBHeads()
            _, expected = tr.validate(trainer, loader, tr.TwinLiteLoss(), weighting(), CPU)
            checkpoint = root / "tiny.pth"
            torch.save({"model_state_dict": {}}, checkpoint)
            output = io.StringIO()
            with patch("src.models.twindrive_v2.TwinDriveV2LaneFix", return_value=standalone), \
                    patch.object(torch.cuda, "is_available", return_value=False), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                actual = ev.evaluate("v2lf", checkpoint, root, batch_size=2, workers=0)
            self.assertEqual(tuple(standalone.seen.shape), (2, 3, 360, 640))
            self.assertTrue(torch.equal(trainer.seen, standalone.seen))
            self.assertAlmostEqual(standalone.seen[0, 0, 0, 0].item(), (1-.485)/.229, places=5)
            self.assertEqual(actual, {k: v for k, v in expected.items() if not k.startswith("val_")})
            for label in ("BDD drivable", "IDD drivable", "BDD lanes", "BDD ego lane",
                          "precision", "recall", "BDD checkpoint score", "FP32"):
                self.assertIn(label, output.getvalue())

    def test_wrapper_forwards_batch_size_and_workers(self):
        args = run_pipeline.parse_args(["--mode", "eval", "--arch", "v2lf", "--batch-size", "3", "--workers", "0"])
        with patch.object(run_pipeline, "parse_args", return_value=args), \
                patch.object(run_pipeline, "run_command") as commands, contextlib.redirect_stdout(io.StringIO()):
            run_pipeline.main()
        evaluation, = [call.args[1] for call in commands.call_args_list if "twin/src/evaluate.py" in call.args[1]]
        self.assertEqual(evaluation[evaluation.index("--batch-size") + 1], "3")
        self.assertEqual(evaluation[evaluation.index("--workers") + 1], "0")
