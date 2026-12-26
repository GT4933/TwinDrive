"""Reference inference, segmentation and HUD checks without training or local weights."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_pipeline
from twin.src import infer
from src.models.twindrive_v2 import TwinDriveV2LaneFix
from src.utils import checkpoints
from src.utils.dataset import validation_transform


class InferenceWeightsTests(unittest.TestCase):
    def test_default_and_override(self):
        ref = Path(run_pipeline.__file__).parent / "twin/weights_v2lf_run_baseline_A_seed42/best_model.pth"
        self.assertEqual(checkpoints.resolve_weights("auto"), ref)
        self.assertEqual(checkpoints.resolve_weights("v2lf"), ref)
        self.assertEqual(checkpoints.resolve_weights("v1"), ref.parents[1] / "weights/best_model.pth")
        self.assertEqual(checkpoints.resolve_weights("v2", "older model.pth"), Path("older model.pth"))
        with self.assertRaisesRegex(ValueError, "--weights"):
            checkpoints.resolve_weights("v2")
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(checkpoints, "REFERENCE", Path(folder) / "missing.pth"):
            with self.assertRaisesRegex(FileNotFoundError, "missing.pth"):
                infer.ADASInferencePipeline(device="cpu")

    def test_wrapper_uses_one_checkpoint_and_preserves_paths(self):
        for flags, expected in [
            (["--mode", "eval"], checkpoints.REFERENCE),
            (["--mode", "demo", "--video", "test clip.mp4"], checkpoints.REFERENCE),
            (["--mode", "eval", "--weights", "my model.pth"], Path("my model.pth")),
        ]:
            args = run_pipeline.parse_args(flags)
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "run_command") as launch, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            commands = [c.args[1] for c in launch.call_args_list if "--weights" in c.args[1]]
            self.assertEqual(len(commands), 3 if args.mode == "eval" else 2)
            self.assertEqual(commands[0][1], "twin/src/benchmark.py")
            self.assertEqual(commands[0][commands[0].index("--arch")+1], args.arch)
            self.assertEqual(commands[0][commands[0].index("--resize-mode")+1], args.resize_mode)
            for cmd in commands:
                self.assertEqual(Path(cmd[cmd.index("--weights") + 1]), expected)
            if args.video:
                self.assertIn(args.video, commands[0])
                self.assertIn(args.video, commands[-1])

    def test_metadata_and_legacy_data_parallel_weights(self):
        model = TwinDriveV2LaneFix()
        state = {"module." + k: v for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny model.pth"
            torch.save(state, path)
            loaded, arch = checkpoints.load_model("auto", path, "cpu")
            self.assertEqual(arch, "v2lf")
            self.assertFalse(loaded.training)
            self.assertTrue(all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items()))
            with self.assertRaisesRegex(ValueError, "Requested v2 .*v2lf"):
                checkpoints.load_model("v2", path, "cpu")
            torch.save({"args": {"arch": "v1"}, "model_state_dict": state}, path)
            with self.assertRaisesRegex(ValueError, "declares v1"):
                checkpoints.load_model("auto", path, "cpu")
            torch.save({"args": {"arch": "v2lf"}, "model_state_dict": state,
                        "run_id": "example", "progress": {"updates": 12, "best_update": 6}}, path)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                checkpoints.load_model("auto", path, "cpu")
            self.assertIn("run ID example | update 12", log.getvalue())


class Probe(torch.nn.Module):
    def forward(self, x):
        self.last = x
        self.flags = (torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu"), x.dtype)
        return x.split(1, dim=1)


class ReferenceInferenceTests(unittest.TestCase):
    def test_shared_resize_rgb_normalization_and_precision(self):
        bgr = np.random.default_rng(42).integers(0, 256, (83, 127, 3), dtype=np.uint8)
        model = Probe().eval()
        expected = validation_transform()(image=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))["image"]
        with patch.object(infer, "load_model", return_value=(model, "v2lf")) as load, \
                torch.amp.autocast("cpu"):
            engine = infer.ADASInferencePipeline(device="cpu", use_ego=True, resize_mode="stretch")
            load.assert_called_once_with("auto", None, torch.device("cpu"))
            self.assertEqual(model.flags, (True, False, torch.float32))
            with patch.object(engine.trajectory_engine, "process_frame",
                              wraps=engine.trajectory_engine.process_frame) as process:
                hud, _, _ = engine.process_image(bgr)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(model.flags, (True, False, torch.float32))
            self.assertTrue(torch.equal(model.last[0], expected))
            self.assertEqual(hud.shape, bgr.shape)
            road, lane, ego = process.call_args.args
            np.testing.assert_array_equal(road, expected[0].numpy() > 0)
            np.testing.assert_array_equal(lane, expected[1].numpy() > 0)
            np.testing.assert_array_equal(ego, (expected[2].numpy() > 0) & (road > 0))

    def test_invalid_outputs_stop_before_trajectory(self):
        model = Probe().eval()
        with patch.object(infer, "load_model", return_value=(model, "v2lf")):
            engine = infer.ADASInferencePipeline(device="cpu")
        with patch.object(engine.trajectory_engine, "process_frame") as process:
            for value in (float("nan"), float("inf")):
                with patch.object(model, "forward", return_value=(torch.tensor(value),) * 3), \
                        self.assertRaisesRegex(FloatingPointError, "inference frame"):
                    engine.process_image(np.zeros((12, 18, 3), dtype=np.uint8))
            process.assert_not_called()


class InferenceThresholdTests(unittest.TestCase):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    def pipeline(self, arch="v2lf", **options):
        model = Probe().eval()
        # Four columns with foreground probabilities near 0.27, 0.50, 0.73 and 0.88.
        logits = torch.tensor([[[[-1., 0., 1., 2.]]]])
        ego = logits.flip(-1)
        if arch == "base":
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)
        heads = (logits, logits, ego) if arch == "v2lf" else (logits, logits)
        model.forward = lambda x: heads
        with patch.object(infer, "load_model", return_value=(model, arch)):
            return infer.ADASInferencePipeline(device="cpu", **options)

    def test_defaults_strict_boundary_and_independent_thresholds(self):
        default = self.pipeline().predict(self.frame)
        for mask in (default.road_mask, default.lane_mask):
            np.testing.assert_array_equal(mask, [[0, 0, 1, 1]])
        np.testing.assert_array_equal(default.raw_ego_mask, [[1, 1, 0, 0]])
        np.testing.assert_array_equal(default.constrained_ego_mask, [[0, 0, 0, 0]])
        custom = self.pipeline(road_thresh=.4, lane_thresh=.8, ego_thresh=.3).predict(self.frame)
        np.testing.assert_array_equal(custom.road_mask, [[0, 1, 1, 1]])
        np.testing.assert_array_equal(custom.lane_mask, [[0, 0, 0, 1]])
        np.testing.assert_array_equal(custom.raw_ego_mask, [[1, 1, 1, 0]])
        np.testing.assert_array_equal(custom.constrained_ego_mask, [[0, 1, 1, 0]])
        for head in ("road_prob", "lane_prob", "ego_prob"):
            np.testing.assert_array_equal(getattr(default, head), getattr(custom, head))
        endpoints = self.pipeline(road_thresh=1, lane_thresh=0, ego_thresh=0).predict(self.frame)
        self.assertTrue(endpoints.lane_mask.all() and endpoints.raw_ego_mask.all())
        self.assertFalse(endpoints.road_mask.any() or endpoints.constrained_ego_mask.any())

    def test_ego_default_and_opt_out(self):
        self.assertTrue(self.pipeline().use_ego)
        for arch in ("v1", "v2", "base"):
            self.assertFalse(self.pipeline(arch).use_ego)
        self.assertFalse(self.pipeline(use_ego=False).use_ego)
        for flags, expected in [([],None), (["--no-ego"],False), (["--use-ego"],True)]:
            args = run_pipeline.parse_args(["--mode","eval",*flags])
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "run_command") as launch, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            hud = next(c.args[1] for c in launch.call_args_list if "infer.py" in str(c.args[1]))
            with patch.object(infer,"run_batch_inference") as run:
                infer.main(hud[2:])
            self.assertIs(run.call_args.kwargs["use_ego"], expected)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_pipeline.parse_args(["--use-ego","--no-ego"])

    def test_only_enabled_hud_and_trajectory_receive_constrained_ego(self):
        for arch, enabled in (("v2lf", False), ("v2lf", True), ("v1", True), ("base", True)):
            engine = self.pipeline(arch, use_ego=enabled, road_thresh=.4, lane_thresh=.8)
            with patch.object(engine.trajectory_engine, "process_frame",
                              return_value={"mode": "NO_DETECTION", "offset_cm": None}) as process, \
                    patch.object(engine.hud_visualizer, "draw_hud", return_value=self.frame) as draw:
                pred = engine.predict(self.frame)
                process.assert_not_called()
                draw.assert_not_called()
                if arch == "v2lf":
                    np.testing.assert_array_equal(pred.raw_ego_mask, [[1, 1, 0, 0]])
                    np.testing.assert_array_equal(pred.constrained_ego_mask, [[0, 1, 0, 0]])
                else:
                    self.assertIsNone(pred.ego_prob)
                    self.assertIsNone(pred.raw_ego_mask)
                    self.assertIsNone(pred.constrained_ego_mask)
                with patch.object(engine, "predict", return_value=pred) as predict:
                    _, _, fps = engine.process_image(self.frame)
                predict.assert_called_once_with(self.frame)
                self.assertEqual(fps, pred.fps)
                expected = pred.constrained_ego_mask if enabled else None
                self.assertIs(process.call_args.args[2], expected)
                self.assertIs(draw.call_args.kwargs["ego_mask"], expected)
                self.assertEqual(draw.call_args.args[3]["offset_status"], "unavailable")
                self.assertIs(process.call_args.kwargs["lane_prob"], pred.lane_prob)
                self.assertEqual(engine.trajectory_engine.MIN_LINE_CONFIDENCE, .7)

    def test_bad_thresholds_rejected_before_loading(self):
        with patch.object(infer, "load_model") as load, contextlib.redirect_stderr(io.StringIO()):
            for head in ("road", "lane", "ego"):
                for value in ("nan", "inf", "-inf", "-0.01", "1.01"):
                    with self.subTest(head=head, value=value):
                        with self.assertRaisesRegex(ValueError, "finite"):
                            infer.ADASInferencePipeline(**{f"{head}_thresh": float(value)})
                        for parse in (infer.main, run_pipeline.parse_args):
                            with self.assertRaises(SystemExit) as error:
                                parse([f"--{head}-thresh={value}"])
                            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()

    def test_wrapper_forwards_thresholds_to_images_and_video_only(self):
        flags = ["--road-thresh", "0.4", "--lane-thresh", "0.8", "--ego-thresh", "0.3", "--use-ego",
                 "--resize-mode", "stretch", "--camera-geometry",
                 str(Path(__file__).parents[1] / "camera_geometry.example.json")]
        for extra, target in (([], "run_batch_inference"),
                              (["--video", "a clip.mp4", "--smooth", "0.7"], "run_video_inference")):
            args = run_pipeline.parse_args(["--mode", "eval", *flags, *extra])
            with patch.object(run_pipeline, "parse_args", return_value=args), \
                    patch.object(run_pipeline, "run_command") as launch, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline.main()
            benchmark, evaluation, hud = [call.args[1] for call in launch.call_args_list if "--weights" in call.args[1]]
            self.assertEqual(benchmark[benchmark.index("--resize-mode")+1], "stretch")
            self.assertNotIn("--camera-geometry", benchmark)
            for flag in flags:
                if flag.startswith("--"):
                    self.assertNotIn(flag, evaluation)
            with patch.object(infer, target) as run:
                infer.main(hud[2:])
            kwargs = run.call_args.kwargs
            self.assertEqual((kwargs["road_thresh"], kwargs["lane_thresh"], kwargs["ego_thresh"]), (.4, .8, .3))
            self.assertTrue(kwargs["use_ego"])
            self.assertEqual(kwargs["resize_mode"], "stretch")
            self.assertEqual(kwargs["camera_geometry"], infer.CameraGeometry())
            if extra:
                self.assertEqual(kwargs["ema_alpha"], 0.7)


if __name__ == "__main__":
    unittest.main()
