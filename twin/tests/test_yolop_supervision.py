"""Check lane policy without launching a model, teacher, or training command."""
import contextlib
import io
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_pipeline
from twin.src.train import LossTotals, TaskWeighting, TwinLiteLoss, check_resume_options, parse_args
from twin.src.utils.dataset import TwinDriveTrainingDataset, TwinLiteNetDataset
from twin.src.utils.pseudo_supervision import SELF_TRAINING, YOLOP, yolop_exclusions


class YolopTests(unittest.TestCase):
    def test_crop_rechecks_yolop_without_suppressing_human_negatives(self):
        from albumentations import Compose, Crop
        from albumentations.pytorch import ToTensorV2

        def crop(x):
            return Compose([Crop(x_min=x, y_min=0, x_max=x+2, y_max=2), ToTensorV2()],
                           additional_targets={"drivable": "mask", "lanes": "mask", "ego": "mask"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idd, bdd = "idd_lite_96_649255.png", "bdd_negative.png"
            blank = np.zeros((2, 6), np.uint8)
            road = np.array([[255, 255, 0, 255, 0, 255]] * 2, np.uint8)
            pseudo = np.array([[255, 0, 0, 0, 128, 128]] * 2, np.uint8)
            for folder, mask in (("images", road), ("masks_drivable", road), ("masks_lanes", blank),
                                 ("masks_ego", blank), (YOLOP, pseudo), (SELF_TRAINING, pseudo)):
                path = root / folder
                path.mkdir()
                for name in ([idd] if folder in (YOLOP, SELF_TRAINING) else [idd, bdd]):
                    self.assertTrue(cv2.imwrite(str(path / name), mask))

            for with_ego in (True, False):
                ds = TwinDriveTrainingDataset(root, with_ego=with_ego, pseudo_lanes=True,
                                              pseudo_dir_name=YOLOP, pseudo_weight=.4, transform=crop(2))
                i = ds.filenames.index(idd)
                sample, road_weight = ds[i]
                image, roads, lanes, weight = sample[:4]
                self.assertEqual(roads.tolist(), [[0, 1]] * 2)
                self.assertEqual(road_weight.item(), 1)
                self.assertEqual(weight.item(), 0)
                self.assertTrue((lanes == 255).all())
                if with_ego:
                    self.assertTrue((sample[4] == 255).all())
                z = torch.zeros(1, 1, 2, 2)
                stats = LossTotals()
                losses = TwinLiteLoss(lane_loss="tversky", lane_focal_gamma=2)(
                    z, z, roads[None], lanes[None], weight[None], stats=stats)
                self.assertEqual(losses["lane"].item(), 0)
                self.assertGreater(losses["drivable"].item(), 0)
                report = stats.report(TaskWeighting(["drivable", "lane"]), "train")
                for field in ("weight", "images", "pixels"):
                    self.assertEqual(report["train_lane_" + field], 0)

                human, _ = ds[ds.filenames.index(bdd)]
                self.assertTrue((human[2] == 0).all())
                self.assertEqual(human[3].item(), 1)
                ds.transform = crop(4)
                ignored, _ = ds[i]
                self.assertTrue((ignored[2] == 255).all())
                self.assertEqual(ignored[3].item(), 0)
                # The original IDD image is still eligible on a subsequent positive crop.
                ds.transform = crop(0)
                kept, _ = ds[i]
                self.assertEqual(kept[2].tolist(), [[1, 0]] * 2)
                self.assertAlmostEqual(kept[3].item(), .4)

            other = TwinDriveTrainingDataset(root, pseudo_lanes=True, pseudo_dir_name=SELF_TRAINING,
                                              transform=crop(2))
            teacher, _ = other[other.filenames.index(idd)]
            self.assertTrue(torch.equal(teacher[0], image))
            self.assertTrue(torch.equal(teacher[1], roads))
            self.assertTrue((teacher[2] == 0).all())
            self.assertEqual(teacher[3].item(), .5)
            self.assertTrue(np.array_equal(cv2.imread(str(root / YOLOP / idd), -1), pseudo))

    def test_pipeline_opt_in_and_generation(self):
        destinations = set()
        for flags, exists, weight, generate in [
            (["--no-semantic"], True, None, False),
            ([], False, None, False),
            (["--no-semantic", "--yolop"], True, 0.25, False),
            (["--yolop", "--pseudo-weight", "0.4"], False, 0.4, True),
            (["--yolop", "--pseudo-weight", "0"], False, None, False),
        ]:
            args = run_pipeline.parse_args(["--mode", "full", *flags])
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "check_pseudo_lanes", return_value=exists), \
                    patch.object(run_pipeline, "run_command") as commands, \
                    contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            cmds = [c.args[1] for c in commands.call_args_list]
            self.assertEqual(any("make_yolop_lanes.py" in c for c in cmds), generate)
            cmd, = [c for c in cmds if "twin/src/train.py" in c]
            actual = parse_args(shlex.split(cmd.split("twin/src/train.py")[1]))
            self.assertEqual(actual.pseudo_lanes, weight is not None)
            self.assertEqual(actual.semantic_weight, args.semantic_weight)
            if weight is not None:
                self.assertEqual(actual.pseudo_dir, YOLOP)
                self.assertEqual(actual.pseudo_weight, weight)
            evaluation, = [c for c in cmds if "twin/src/evaluate.py" in c]
            self.assertEqual(Path(evaluation[evaluation.index("--weights") + 1]),
                             Path(actual.out_dir) / "best_model.pth")
            destinations.add(actual.out_dir)
        self.assertEqual(len(destinations), 4)

    def test_arguments_and_resume(self):
        self.assertFalse(parse_args([]).pseudo_lanes)
        self.assertFalse(parse_args(["--no-pseudo-lanes"]).pseudo_lanes)
        old = parse_args(["--pseudo-lanes"])
        self.assertEqual((old.pseudo_dir, old.pseudo_weight), (SELF_TRAINING, 0.5))
        args = parse_args(["--pseudo-lanes", "--pseudo-dir", YOLOP])
        self.assertEqual(args.pseudo_weight, 0.25)
        check_resume_options(vars(args), parse_args(["--yolop"]))
        self.assertNotEqual(args.out_dir, parse_args([]).out_dir)
        for flags in ([], ["--pseudo-lanes"], ["--yolop", "--pseudo-weight", "0.5"]):
            with self.assertRaises(ValueError):
                check_resume_options(vars(args), parse_args(flags))
        without_review = vars(args).copy()
        del without_review["yolop_review"]
        with self.assertRaisesRegex(ValueError, "YOLOP review"):
            check_resume_options(without_review, args)
        with contextlib.redirect_stderr(io.StringIO()):
            for parse in (parse_args, run_pipeline.parse_args):
                for value in ("-1", "inf", "nan"):
                    with self.assertRaises(SystemExit):
                        parse(["--yolop", "--pseudo-weight", value])
                with self.assertRaises(SystemExit):
                    parse(["--yolop", "--no-pseudo-lanes"])

    def test_exclusion_only_changes_yolop_lane_supervision(self):
        excluded = yolop_exclusions()
        self.assertEqual(len(excluded), 132)
        names = [min(excluded), "idd_lite_96_649255.png", "idd_lite_10_ignore.png"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            road = np.array([[255, 0, 128]], np.uint8)
            pseudo = np.array([[255, 0, 255]], np.uint8)
            blank = np.zeros_like(road)
            for folder, mask in (("images", cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR)),
                                 ("masks_drivable", road), ("masks_lanes", blank), ("masks_ego", blank),
                                 (YOLOP, pseudo), (SELF_TRAINING, pseudo)):
                (root / folder).mkdir()
                for name in names:
                    data = np.full_like(mask, 128) if folder == YOLOP and name == names[2] else mask
                    self.assertTrue(cv2.imwrite(str(root / folder / name), data))
            transform = TwinLiteNetDataset(root, is_train=False, image_size=(3, 1)).transform
            for folder, enabled in [(YOLOP, True), (YOLOP, False), (SELF_TRAINING, True)]:
                ds = TwinDriveTrainingDataset(root, transform=transform, with_ego=True,
                                              pseudo_lanes=enabled, pseudo_dir_name=folder)
                self.assertEqual(len(ds), 3)
                for i, name in enumerate(ds.filenames):
                    (_, roads, lanes, weight, ego), road_weight = ds[i]
                    self.assertEqual(road_weight.item(), 1)
                    self.assertEqual(roads.tolist(), [[1, 0, 255]])
                    self.assertTrue((ego == 255).all())
                    if enabled and (folder == SELF_TRAINING or name == names[1]):
                        self.assertEqual(lanes.tolist(), [[1, 0, 255]])
                        self.assertEqual(weight.item(), 0.5 if folder == SELF_TRAINING else 0.25)
                    else:
                        self.assertEqual(weight.item(), 0)
                        self.assertTrue((lanes == 255).all())
                        z = torch.zeros(1, 1, 1, 3)
                        loss = TwinLiteLoss()(z, z, roads[None], lanes[None], weight[None])
                        self.assertEqual(loss["lane"].item(), 0)
                        self.assertGreater(loss["drivable"].item(), 0)
            with self.assertRaisesRegex(ValueError, "training-only"):
                TwinLiteNetDataset(root, is_train=False, pseudo_lanes=True, pseudo_dir_name=YOLOP)
