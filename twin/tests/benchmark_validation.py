"""Opt-in real checkpoint parity checks. Hook overhead makes these timings unsuitable for reporting."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from twin.src import benchmark as cli
from twin.tests.hc6_validation import MODELS as HC_MODELS, VAL, MANIFEST_SHA, digest
from twin.src.lr6_video import WEIGHTS, EXPECTED
from src.utils import benchmarking as bench
from src.infer import ADASInferencePipeline
from src.utils.pipeline_benchmark import Profile

MODELS = {**HC_MODELS, "LR5": (WEIGHTS, EXPECTED)}


class BenchmarkValidation(unittest.TestCase):
    def test_profile_preserves_guidance_and_hud(self):
        for name, er in (("A", False), ("LF2", False), ("LR5", False), ("A", True), ("LR5", True)):
            path, sha = MODELS[name]
            self.assertEqual(digest(path), sha)
            pipe = ADASInferencePipeline(weights_path=path, temporal=True, ema_alpha=.4, device="cuda",
                                         reliable_guidance=er)
            draw = pipe.hud_visualizer.draw_hud

            def fixed_fps(*args, **kwargs):
                kwargs["fps"] = 25.
                return draw(*args, **kwargs)

            frames = [cv2.imread(str(p)) for p in bench.image_paths(VAL / "images", 6)]
            frames.append(cv2.resize(frames[0], (800, 600)))
            with patch.object(pipe.hud_visualizer, "draw_hud", side_effect=fixed_fps):
                expected = [pipe.process_image(frame)[:2] for frame in frames]
                pipe.trajectory_engine.reset()
                pipe.profile = Profile()
                try:
                    for frame, (hud, telemetry) in zip(frames, expected, strict=True):
                        actual, data, _ = pipe.process_image(frame)
                        pipe.profile.finish(data, 0, 0)
                        np.testing.assert_array_equal(hud, actual, err_msg=name)
                        self.assertEqual(data.keys(), telemetry.keys())
                        for key in data:
                            np.testing.assert_equal(data[key], telemetry[key], err_msg=f"{name} {key}")
                finally:
                    pipe.profile.detach()
                    pipe.profile = None

    def test_reference(self):
        self.check_model("A", 5480)

    def test_lf2(self):
        self.check_model("LF2", 4384)

    def test_lr5(self):
        self.check_model("LR5", 4932)

    def check_model(self, name, update):
        self.assertTrue(torch.cuda.is_available())
        self.assertEqual(digest(VAL.parent / "manifest.json"), MANIFEST_SHA)
        path, sha = MODELS[name]
        flags = [] if name == "A" else ["--weights", str(path)]
        args = cli.parse_args(flags + ["--expected-sha256", sha, "--warmup", "1", "--samples", "4",
                                      "--iterations", "2", "--repeats", "1"])
        captured = []

        def capture(model, inputs, outputs):
            self.assertFalse(model.training)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "ieee")
            self.assertTrue(torch.backends.cudnn.deterministic)
            captured.append((inputs[0].cpu().clone(), [x.cpu().clone() for x in outputs]))

        load = bench.load_model

        def observed_load(*args, **kwargs):
            model, arch = load(*args, **kwargs)
            model.register_forward_hook(capture)
            return model, arch

        with patch.object(bench, "load_model", side_effect=observed_load):
            result = bench.benchmark(args, torch.device("cuda"))
        self.assertEqual(result["checkpoint"]["sha256"], sha)
        self.assertEqual(result["checkpoint"]["update"], update)
        for phase in (result, result["sustained"]):
            trace = phase["memory"]
            self.assertGreaterEqual(len(trace["samples"]), 2)
            for key in ("allocated", "reserved"):
                self.assertGreater(trace["allocator_peak_bytes"][key], 0)
                self.assertGreaterEqual(trace["allocator_peak_bytes"][key], trace["summary_bytes"][key]["max"])
            for sample in trace["samples"]:
                usage = sample["bytes"]
                self.assertLessEqual(usage["allocated"], usage["reserved"])
                self.assertLessEqual(usage["device_used"], usage["device_total"])
        for stage in bench.STAGES:
            timings = sorted(r[stage] for r in result["frame_ms"])
            self.assertAlmostEqual(result["percentiles_ms"][stage]["median"], (timings[1]+timings[2])/2)
        self.assertEqual(len(captured), 7)
        # The benchmark enqueues one dummy warm-up, four real inputs and two resident forwards.
        real = captured[1:5]
        for i in range(2):
            self.assertTrue(torch.equal(captured[5+i][0], real[i][0]))
        pipeline = ADASInferencePipeline(weights_path=path, device="cuda")
        with pipeline.model.register_forward_hook(capture):
            for item, (image, logits) in zip(result["frame_ms"], real, strict=True):
                pipeline.predict(cv2.imread(str(VAL / "images" / item["input"])))
                actual, heads = captured[-1]
                self.assertTrue(torch.equal(actual, image), item["input"])
                self.assertEqual(len(heads), 3)
                for a, b in zip(heads, logits, strict=True):
                    self.assertTrue(torch.equal(a, b), item["input"])
