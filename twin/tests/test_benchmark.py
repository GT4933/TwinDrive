"""B1–B3 checks without local checkpoints, training, or a GPU."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from twin.src import benchmark as cli
from src.utils import benchmarking as bench
from src.utils.checkpoints import REFERENCE, resolve_weights
from src.utils.frame_geometry import FrameGeometry


class BenchmarkTests(unittest.TestCase):
    def test_defaults_and_mode_guards(self):
        args = cli.parse_args([])
        self.assertEqual(args.mode, "checkpoint")
        self.assertEqual(resolve_weights(args.arch, args.weights), REFERENCE)
        self.assertEqual(cli.parse_args(["--mode", "architecture"]).mode, "architecture")
        with redirect_stderr(io.StringIO()):
            for flags in (["--samples", "0"], ["--iterations", "-1"], ["--repeats", "0"],
                          ["--warmup", "0"], ["--video", "a", "--source", "b"],
                          ["--mode", "architecture", "--weights", "a"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    cli.parse_args(flags)

    def test_image_subset_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(ValueError, "No images"):
                list(bench.frames(path, None, 2))
            for name in ("bdd1.png", "idd1.png", "bdd0.png", "idd2.jpg", "ignore.txt"):
                (path / name).touch()
            self.assertEqual([p.name for p in bench.image_paths(path, 2)], ["bdd0.png", "idd2.jpg"])
            self.assertEqual(len(bench.image_paths(path, 100)), 4)
            with self.assertRaisesRegex(ValueError, "decode image"):
                list(bench.frames(path, None, 2))

    def test_spatial_split_matches_original_transform(self):
        rng = np.random.default_rng(42)
        for base in (True, False):
            transform = bench.validation_transform(base=base)
            for mode in ("letterbox", "stretch"):
                for w, h in ((640, 360), (1280, 720), (801, 603), (360, 640)):
                    bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                    geom = FrameGeometry.for_frame(bgr, mode)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    original = rgb if geom.content_size == (640, 360) else geom.prepare(rgb)
                    expected = transform(image=original)["image"]
                    tensor, row = bench.timed_forward(lambda x: (x,), bgr, transform, torch.device("cpu"), mode)
                    self.assertTrue(torch.equal(tensor[0], expected), (base, mode, w, h))
                    self.assertEqual(row["size"], [w, h])

    def test_report_real_frames_and_separate_warmup(self):
        calls = []
        class Probe(torch.nn.Module):
            def forward(self, tensor):
                calls.append((torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu"),
                              tensor.dtype, tensor.shape))
                return (tensor[:, :1],)

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            weights = root / "my model.pth"
            weights.write_bytes(b"fixture")
            expected = hashlib.sha256(weights.read_bytes()).hexdigest()
            report = root / "result.json"
            for index in range(2):
                self.assertTrue(cv2.imwrite(str(root / f"{index}.png"), np.zeros((64, 96, 3), np.uint8)))
            flags = ["--source", folder, "--weights", str(weights), "--report", str(report),
                     "--warmup", "2", "--iterations", "3", "--repeats", "2", "--device", "cpu"]
            with patch.object(bench, "load_model", return_value=(Probe().eval(), "v2lf")) as load:
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    cli.main(flags + ["--expected-sha256", "0"*64])
                load.assert_not_called()
                with torch.autocast("cpu"):
                    cli.main(flags + ["--expected-sha256", expected])
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                with self.assertRaises(FileExistsError):
                    cli.main(flags)
                load.assert_called_once()
            self.assertEqual(calls, [(True, False, torch.float32, (1, 3, 360, 640))] * (2+2+6))
            data = json.loads(report.read_text())
            self.assertEqual(data["frame_count"], 2)
            self.assertEqual(data["checkpoint"]["sha256"], expected)
            self.assertEqual(data["sustained"]["resident_inputs"], 2)
            self.assertEqual(len(data["sustained"]["repeat_ms_per_frame"]), 2)
            for key in bench.STAGES:
                self.assertAlmostEqual(data["mean_ms"][key], sum(r[key] for r in data["frame_ms"])/2)
                self.assertAlmostEqual(data["percentiles_ms"][key]["median"], data["mean_ms"][key])
            for phase in (data, data["sustained"]):
                self.assertGreaterEqual(len(phase["memory"]["samples"]), 2)
                self.assertEqual(phase["memory"]["allocator_peak_bytes"], {})
            self.assertAlmostEqual(data["forward_fps"], 1000 / data["mean_ms"]["forward"])

    def test_invalid_logits_stop_timing(self):
        with self.assertRaises(FloatingPointError):
            bench.sustained(lambda x: (x,), [torch.full((1,), float("nan"))], 1, 1)
