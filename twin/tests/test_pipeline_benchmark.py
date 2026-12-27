"""B4–B5 stage accounting and full MP4 verification on CPU."""
import contextlib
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
from src import infer
from src.utils import pipeline_benchmark as pb


class PipelineBenchmarkTests(unittest.TestCase):
    def test_cli_guards(self):
        pipeline = ["--mode", "pipeline", "--video", "clip"]
        self.assertFalse(cli.parse_args(pipeline).er_guidance)
        self.assertTrue(cli.parse_args(pipeline + ["--er-guidance"]).er_guidance)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.parse_args(["--er-guidance"])
            for flags in ([], ["--video", "clip", "--samples", "2"], ["--video", "clip", "--smooth", "nan"],
                          ["--video", "clip", "--iterations", "5"], ["--video", "clip", "--repeats", "3"]):
                with self.assertRaises(SystemExit):
                    cli.parse_args(["--mode", "pipeline", *flags])
            with self.assertRaises(SystemExit):
                cli.parse_args(["--smooth", "0"])

    def test_passes(self):
        calls = []

        class Model(torch.nn.Module):
            def forward(self, x):
                calls.append(x.shape)
                return x[:, :1], x[:, 1:2], x[:, 2:]

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            video = root / "test.mp4"
            weights = root / "weights"
            weights.write_bytes(b"fixture")
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                for n in range(3):
                    writer.write(np.full((240, 320, 3), n*100, np.uint8))
            finally:
                writer.release()
            report = root / "timing.json"
            flags = ["--mode", "pipeline", "--video", str(video), "--device", "cpu", "--warmup", "1",
                     "--weights", str(weights), "--report", str(report), "--smooth", "0", "--er-guidance"]
            with patch.object(infer, "load_model", return_value=(Model().eval(), "v2lf")), \
                    patch.object(infer.HUDVisualizer, "draw_hud", autospec=True,
                                 side_effect=infer.HUDVisualizer.draw_hud) as draw, \
                    patch.object(pb, "verify_video", wraps=pb.verify_video) as verify:
                cli.main(flags)
                verify.assert_called_once()
                self.assertEqual(draw.call_count, 6)
                self.assertEqual(len(calls), 10)
                with self.assertRaises(FileExistsError):
                    cli.main(flags)
                verify.side_effect = OSError("failed verification")
                flags[flags.index(str(report))] = str(root / "failed.json")
                with self.assertRaisesRegex(OSError, "failed verification"):
                    cli.main(flags)
                self.assertFalse((root / "failed.json").exists())
            result = json.loads(report.read_text())
            self.assertTrue(result["er_guidance"])
            self.assertEqual(result["smooth"], 0)
            self.assertEqual(set(result["passes"]), {"headless", "hud", "video"})
            for mode, data in result["passes"].items():
                self.assertEqual(data["size"], [320, 240])
                self.assertEqual(data["frame_count"], 3)
                self.assertNotIn("offset_normalized", data["mean_ms"])
                self.assertIn("offset", data["trajectory_detail_ms"])
                self.assertEqual(sum(x["count"] for x in data["by_mode"].values()), 3)
                self.assertAlmostEqual(data["fps"], 3000 / data["wall_ms"])
                totals = [r["frame_total"] for r in data["frame_ms"]]
                self.assertEqual(data["over_budget_frames"], sum(t > 40 for t in totals))
                self.assertAlmostEqual(data["frame_latency_ms"]["median"], sorted(totals)[1])
                self.assertLessEqual(sum(totals), data["wall_ms"])
                self.assertEqual(data["percentiles_ms"].keys(), data["mean_ms"].keys())
                self.assertEqual(data["trajectory_percentiles_ms"].keys(), data["trajectory_detail_ms"].keys())
                self.assertGreaterEqual(len(data["memory"]["samples"]), 2)
                self.assertEqual(data["memory"]["allocator_peak_bytes"], {})
                for name, group in data["by_mode"].items():
                    times = [r["frame_total"] for r in data["frame_ms"] if r["mode"] == name]
                    self.assertAlmostEqual(group["frame_latency_ms"]["p99"], np.percentile(times, 99))
                self.assertEqual("hud" in data["mean_ms"], mode != "headless")
                self.assertEqual("write" in data["mean_ms"], mode == "video")
                self.assertEqual(data["verification_ms"] is None, mode != "video")
                for row in data["frame_ms"]:
                    self.assertGreaterEqual(row["frame_total"], sum(row[k] for k in data["mean_ms"]))
                    self.assertAlmostEqual(sum(row["trajectory_detail"].values()), row["trajectory"])
                    self.assertGreaterEqual(min(row["trajectory_detail"].values()), 0)
                for k, value in data["mean_ms"].items():
                    self.assertAlmostEqual(value, sum(row[k] for row in data["frame_ms"])/3)
                self.assertGreater(data["wall_ms"], sum(data["mean_ms"].values())*3 + data["writer_release_ms"])
            self.assertGreater(result["passes"]["video"]["bytes_written"], 0)

