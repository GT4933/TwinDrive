"""Exercise experiment settings, collation and reductions without training a model."""
import contextlib
import io
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import run_pipeline
from twin.src.train import TwinLiteLoss, check_resume_options, compute_losses, parse_args, subset, unpack
from twin.src.utils.dataset import TwinDriveTrainingDataset, TwinLiteNetDataset
from twin.src.utils.split_data import YOLOP


class SemanticWeightTests(unittest.TestCase):
    def test_pipeline_forwards_weight_without_running_commands(self):
        destinations = []
        for flags, expected in [([], 0.25), (["--no-semantic"], 0.), (["--semantic-weight", "0.4"], 0.4)]:
            args = run_pipeline.parse_args(["--mode", "train", *flags])
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "run_command") as commands, \
                    contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            cmd, = [c.args[1] for c in commands.call_args_list if "twin/src/train.py" in c.args[1]]
            forwarded = parse_args(shlex.split(cmd.split("twin/src/train.py", 1)[1]))
            self.assertEqual(forwarded.semantic_weight, expected)
            evaluation, = [c.args[1] for c in commands.call_args_list if "twin/src/evaluate.py" in c.args[1]]
            self.assertEqual(Path(evaluation[evaluation.index("--weights") + 1]),
                             Path(forwarded.out_dir) / "best_model.pth")
            destinations.append(forwarded.out_dir)
        self.assertNotEqual(destinations[0], destinations[1])

    def test_options_and_resume(self):
        for parse in (parse_args, run_pipeline.parse_args):
            self.assertEqual(parse([]).semantic_weight, 0.25)
            self.assertEqual(parse(["--no-semantic"]).semantic_weight, 0)
            self.assertEqual(parse(["--semantic-weight", "0"]).semantic_weight, 0)
            self.assertEqual(parse(["--semantic-weight", "0.6"]).semantic_weight, 0.6)
            with contextlib.redirect_stderr(io.StringIO()):
                for value in ("-1", "inf", "nan"):
                    with self.assertRaises(SystemExit):
                        parse(["--semantic-weight", value])
                with self.assertRaises(SystemExit):
                    parse(["--no-semantic", "--semantic-weight", "1"])
        baseline, weighted = parse_args(["--no-semantic"]), parse_args([])
        self.assertNotEqual(baseline.out_dir, weighted.out_dir)
        check_resume_options(vars(weighted), weighted)
        with self.assertRaisesRegex(ValueError, "semantic-weight"):
            check_resume_options(vars(weighted), baseline)
        old = {"epochs": weighted.epochs, "arch": weighted.arch}
        check_resume_options(old, parse_args(["--semantic-weight", "1"]))
        with self.assertRaisesRegex(ValueError, "semantic-weight"):
            check_resume_options(old, weighted)

    def test_mixed_loader_and_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["bdd100k_a.png", "bdd_semantic_b.png", "idd_lite_10_c.png"]
            for directory in ("images", "masks_drivable", "masks_lanes", "masks_ego", YOLOP):
                (root / directory).mkdir()
                for name in names:
                    if directory == YOLOP and name != names[2]:
                        continue
                    mask = np.array([[0, 255, 0]], np.uint8)
                    if directory == "masks_drivable" and name != names[0]:
                        mask[0, 2] = 128
                    if directory == "images":
                        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    self.assertTrue(cv2.imwrite(str(root / directory / name), mask))
            val = TwinLiteNetDataset(root, is_train=False, image_size=(3, 1))
            for with_ego in (False, True):
                options = dict(with_ego=with_ego, transform=val.transform, pseudo_lanes=True,
                               pseudo_weight=0.5, pseudo_dir_name=YOLOP)
                ds = TwinDriveTrainingDataset(root, **options)
                batch, weights = next(iter(DataLoader(ds, batch_size=3)))
                self.assertEqual(weights.tolist(), [1, 0.25, 1])
                images, road, lanes, valids, ego = unpack(batch, "cpu")
                self.assertEqual(valids.tolist(), [1, 0, 0.5])
                self.assertTrue((lanes[1] == 255).all())
                self.assertEqual(road[1].tolist(), [[0, 1, 255]])
                self.assertEqual(ego is not None, with_ego)
                if with_ego:
                    self.assertTrue((ego[1:] == 255).all())
                logits = torch.zeros(3, 1, 1, 3)
                logits[1] = 3
                criterion = TwinLiteLoss()
                def fixed_outputs(_):
                    return (logits,) * (3 if with_ego else 2)
                _, losses = compute_losses(fixed_outputs, criterion, images, road, lanes,
                                            valids, ego, road_weights=weights)
                _, primary = compute_losses(fixed_outputs, criterion, images, road, lanes,
                                             valids, ego, road_weights=torch.tensor([1., 0., 1.]))
                individual = [criterion(z, z, r, l)["drivable"] for z, r, l in
                              zip(logits.split(1), road.split(1), lanes.split(1))]
                expected = (individual[0] + 0.25 * individual[1] + individual[2]) / 2.25
                torch.testing.assert_close(losses["drivable"], expected)
                for task in losses.keys() - {"drivable"}:
                    torch.testing.assert_close(losses[task], primary[task])
                baseline = TwinDriveTrainingDataset(root, semantic_weight=0, **options)
                self.assertEqual(baseline.filenames, [names[0], names[2]])
                self.assertEqual(len(subset(baseline, 1)), 1)
                self.assertEqual(baseline[1][1].item(), 1)
                self.assertEqual(TwinDriveTrainingDataset(root, semantic_weight=0.6, **options)[1][1].item(),
                                 torch.tensor(0.6).item())
            self.assertEqual(val.filenames, names)
            self.assertEqual(len(val[0]), 4)

    def test_fractional_denominator_and_ignored_samples(self):
        criterion = TwinLiteLoss()
        z = torch.zeros(2, 1, 1, 3)
        road = torch.tensor([[[0, 1, 255]], [[255, 255, 255]]])
        lane = torch.full_like(road, 255)
        reference = criterion(z[:1], z[:1], road[:1], lane[:1])["drivable"]
        z[0, 0, 0, 2] = 100
        for weights in ([0.25, 1.0], [1.0, 1.0], [0.25, 0.25], [0., 0.]):
            loss = criterion(z, z, road, lane, road_weights=torch.tensor(weights))["drivable"]
            torch.testing.assert_close(loss, reference if weights[0] else torch.zeros_like(reference))
