"""LF6 tests use temporary manifests and constant logits. No optimizer or real run."""
import contextlib
import io
import json
import shlex
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_pipeline
from twin.src import evaluate as ev, train as tr
from twin.tests.test_lane_masks import LaneFixture
from twin.src.utils.prepare_lane_masks import build
from src.utils.lane_versions import LEGACY, LF2, VERSIONS


class Positive(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        return (torch.ones_like(images[:, :1]),) * 3


class VersionTests(LaneFixture):
    def setUp(self):
        super().setUp()
        self.checkpoint = self.project / "model.pth"
        torch.save(dict(model_state_dict={}, identity=dict(manifest="parent")), self.checkpoint)
        self.model = Positive()
        self.report = self.project / "evaluation.json"

    def evaluate(self, version=LEGACY, output=None, folder=None):
        with patch("src.models.twindrive_v2.TwinDriveV2LaneFix", return_value=self.model), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return ev.evaluate("v2lf", self.checkpoint, folder or self.parent / "val", workers=0,
                               lane_version=version, eval_json=output)

    def test_single_pass_two_versions_and_legacy_without_overlay(self):
        legacy = self.evaluate()
        self.assertEqual(legacy["bdd_ll_iou"], 1)
        build(self.project)
        both = self.evaluate("both", self.report)
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(both[LEGACY], legacy)
        self.assertEqual(both[LF2], self.evaluate(LF2))
        self.assertEqual(both[LF2]["bdd_ll_iou"], 894 / (640 * 360))
        for k in legacy:
            if not k.startswith("bdd_ll_"):
                self.assertEqual(both[LF2][k], legacy[k])
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["checkpoint"]["training_lane_version"], LEGACY)
        self.assertEqual(report["images"], 2)
        self.assertEqual(tuple(report["lanes"]), VERSIONS)
        for version, values in report["lanes"].items():
            self.assertEqual(values["images"], 1)
            self.assertEqual(values["score"], tr.selection_score(both[version]))
            self.assertEqual(len(values["manifest_sha256"]), 64)
        self.assertNotEqual(report["lanes"][LF2]["manifest_sha256"], report["g3_manifest_sha256"])
        self.evaluate("both", self.report)
        with self.assertRaises(FileExistsError):
            self.evaluate(LEGACY, self.report)
        self.assertEqual(report, json.loads(self.report.read_bytes()))

    def test_no_fallback_on_bad_or_missing_inputs(self):
        with self.assertRaises(FileNotFoundError):
            self.evaluate(LF2)
        build(self.project)
        name = "bdd100k_1-a.png"
        altered = np.zeros((360, 640), np.uint8)
        cv2.imwrite(str(self.parent / "val/masks_lanes" / name), altered)
        with self.assertRaisesRegex(ValueError, "g3 lane"):
            self.evaluate("both", self.report)
        self.assertFalse(self.report.exists())
        with self.assertRaisesRegex(ValueError, "g3 lane"):
            self.evaluate()
        cv2.imwrite(str(self.dest / "val/masks_lanes" / name), altered)
        with self.assertRaisesRegex(ValueError, "LF2"):
            self.evaluate(LF2)

    def test_guard_membership_and_target_splits(self):
        for split in ("train", "val_semantic"):
            with self.assertRaisesRegex(ValueError, "primary"):
                ev.LaneEvaluation(self.parent / split, LF2, transform=None, with_ego=False)
        build(self.project)
        path = next((self.parent / "val/images").glob("idd_lite_*"))
        path.unlink()
        with self.assertRaisesRegex(ValueError, "membership"):
            self.evaluate("both")

    def test_future_loaders_always_select_the_same_version(self):
        build(self.project)
        for v in VERSIONS:
            args = tr.parse_args(["--workers", "0", "--lane-version", v])
            with patch.object(tr, "DATA_ROOT", self.parent):
                train, val = tr.make_loaders(args, torch.device("cpu"), True)
            for split, loader in (("train", train), ("val", val)):
                self.assertEqual(len(loader.dataset.bdd_lanes), int(v == LF2))
                if v == LF2:
                    path, _ = next(iter(loader.dataset.bdd_lanes.values()))
                    self.assertEqual(path.parent.parent, self.dest / split)
            self.assertFalse(val.dataset.bdd_lane_exclusions)

    def test_resume_legacy_and_mismatched_annotation_guards(self):
        args = tr.parse_args(["--out-dir", str(self.project / "run")])
        old = vars(args).copy()
        del old["lane_version"]
        tr.check_resume_options(old, args)
        args.lane_version = LF2
        with self.assertRaisesRegex(ValueError, "lane-version"):
            tr.check_resume_options(old, args)
        self.assertNotEqual(tr.parse_args([]).out_dir, tr.parse_args(["--lane-version", LF2]).out_dir)

    def test_pre_lf6_checkpoint_schema_and_overlay_fingerprint(self):
        args = tr.parse_args(["--out-dir", str(self.project / "archive")])
        identity = dict(manifest="original")
        files = tr.RunFiles(args, identity)
        old = vars(args).copy()
        del old["lane_version"]
        state = dict(identity=identity, args=old, run_id=files.run_id,
                     progress=dict(best_update=0), history=[])
        torch.save(state, files.latest)
        args.resume = str(files.latest)
        self.assertEqual(tr.RunFiles(args, identity).resume(args)["run_id"], files.run_id)
        args.lane_version = LF2
        with self.assertRaisesRegex(ValueError, "lane-version"):
            tr.RunFiles(args, identity).resume(args)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            tr.RunFiles(args, dict(identity, lane_manifest="different")).resume(args)

    def test_semantic_export_is_road_only(self):
        folder = self.project / "custom" / "val_semantic"
        for key in ("images", "masks_drivable", "masks_lanes", "masks_ego"):
            (folder / key).mkdir(parents=True)
            shape = (8, 12, 3) if key == "images" else (8, 12)
            self.assertTrue(cv2.imwrite(str(folder / key / "bdd_semantic_x.png"), np.zeros(shape, np.uint8)))
        metrics = self.evaluate(output=self.report, folder=folder)
        self.assertTrue(all(k.startswith("semantic_road_") for k in metrics))
        result = json.loads(self.report.read_bytes())
        self.assertEqual(result["shared"], metrics)
        self.assertEqual(result["lanes"], {})


class WrapperTests(unittest.TestCase):
    def test_unsupported_combinations(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                tr.parse_args(["--lane-version", "both"])
            for bad in (["--mode", "train", "--lane-version", "both"],
                        ["--mode", "eval", "--lane-version", LF2, "--skip-eval"],
                        ["--mode", "train", "--arch", "base", "--lane-version", LF2],
                        ["--mode", "demo", "--eval-json", "some.json"]):
                with self.assertRaises(SystemExit):
                    run_pipeline.parse_args(bad)

    def test_forward_to_training_and_scoring_only(self):
        for mode, version in (("train", LF2), ("eval", "both")):
            args = run_pipeline.parse_args(["--mode", mode, "--lane-version", version,
                                            "--eval-json", "report folder/a.json"])
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "run_command") as commands, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            cmds = [c.args[1] for c in commands.call_args_list]
            evaluation, = [c for c in cmds if "twin/src/evaluate.py" in c]
            self.assertEqual(evaluation[evaluation.index("--lane-version")+1], version)
            self.assertEqual(evaluation[evaluation.index("--eval-json")+1], str(args.eval_json))
            inference, = [c for c in cmds if "twin/src/infer.py" in c]
            self.assertNotIn("--lane-version", inference)
            trainers = [c for c in cmds if "twin/src/train.py" in c]
            self.assertEqual(len(trainers), int(mode == "train"))
            if trainers:
                recipe = tr.parse_args(shlex.split(trainers[0].split("twin/src/train.py")[1]))
                self.assertEqual(recipe.lane_version, version)
                self.assertIn(version, recipe.out_dir)
