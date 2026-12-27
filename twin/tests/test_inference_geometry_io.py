"""Geometry and media error tests. All files live in isolated temporary directories."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from twin.src import infer
import run_pipeline


class GeometryTests(unittest.TestCase):
    def test_padding_crop_and_source_alignment(self):
        for size, content, padding in [
            ((1280, 720), (640, 360), (0, 0, 0, 0)),
            ((800, 600), (480, 360), (80, 0, 80, 0)),
            ((360, 640), (202, 360), (219, 0, 219, 0)),
            ((1280, 482), (640, 241), (0, 59, 0, 60)),
        ]:
            frame = np.zeros((*size[::-1], 3), dtype=np.uint8)
            geom = infer.FrameGeometry.for_frame(frame, "letterbox")
            self.assertEqual(geom.content_size, content)
            self.assertEqual(geom.padding, padding)
            mask = np.ones((360, 640), np.uint8)
            geom.content(mask)[:] = 0
            self.assertFalse(geom.source_mask(mask).any())
            geom.content(mask)[20:25, 10:15] = 1
            projected = geom.source_mask(mask)
            self.assertEqual(projected.shape, frame.shape[:2])
            data = geom.source_trajectory(dict(left_x=np.array([12]), left_y=np.array([22]),
                                               ref_y=22, lane_center_x=12))
            self.assertEqual(projected[data["left_y"][0], data["left_x"][0]], 1)
            self.assertAlmostEqual(data["lane_center_x"], 12.5 * size[0] / content[0] - .5)
            self.assertAlmostEqual(data["ref_y"], 22.5 * size[1] / content[1] - .5)
            self.assertEqual(data["coordinate_space"], "source")

    def test_padding_never_becomes_road_or_lane_and_hud_uses_reference_row(self):
        class Foreground(torch.nn.Module):
            def forward(self, x):
                road = torch.ones_like(x[:, :1])
                ego = -road
                ego[:, :, :, 200:440] = 1
                return road, road, ego

        with patch.object(infer, "load_model", return_value=(Foreground(), "v2lf")):
            pipeline = infer.ADASInferencePipeline(device="cpu", lane_thresh=1, use_ego=True)
        for w, h in ((800, 600), (960, 360), (640, 360)):
            frame = np.zeros((h, w, 3), np.uint8)
            pred = pipeline.predict(frame)
            geom = pred.geometry
            self.assertEqual(pred.road_mask.sum(), np.prod(geom.content_size))
            self.assertEqual(np.count_nonzero(pred.lane_prob), np.prod(geom.content_size))
            self.assertTrue(geom.source_mask(pred.road_mask).all())
            self.assertTrue(geom.source_mask(pred.constrained_ego_mask)[:, w // 2].all())
            with patch.object(cv2, "circle", wraps=cv2.circle) as circles:
                hud, data, _ = pipeline.process_image(frame)
            self.assertFalse(frame.any())
            self.assertEqual(hud.shape, frame.shape)
            self.assertEqual(data["mode"], "EGO_LANE_FALLBACK")
            self.assertEqual((pipeline.trajectory_engine.W, pipeline.trajectory_engine.H), geom.content_size)
            self.assertAlmostEqual(data["lane_center_x"], (w - 1) / 2)
            self.assertEqual(circles.call_args.args[1], (round(data["lane_center_x"]), round(data["ref_y"])))

    def test_missing_measurement_clears_smoothing_and_suppresses_markers(self):
        engine = infer.TrajectoryEngine(ema_alpha=0.4)
        empty = np.zeros((360, 640), np.uint8)
        road = empty.copy()
        road[250:, 165:335] = 1
        self.assertEqual(engine.process_frame(road, empty)["direction"], "LEFT")
        data = engine.process_frame(empty, empty)
        self.assertIsNone(engine._ema_offset)
        self.assertIsNone(data["offset_cm"])
        self.assertIsNone(data["lane_center_x"])
        self.assertEqual(data["mode"], "NO_DETECTION")
        self.assertEqual(data["direction"], "UNKNOWN")
        with patch.object(cv2, "circle") as circles:
            infer.HUDVisualizer().draw_hud(np.zeros((360, 640, 3), np.uint8), empty, empty, data)
            circles.assert_not_called()

    def test_input_contract(self):
        for bad in (None, np.zeros((0, 10, 3), np.uint8), np.zeros((10, 10), np.uint8),
                    np.zeros((10, 10, 4), np.uint8), np.zeros((10, 10, 3), np.float32)):
            with self.assertRaises(ValueError):
                infer.FrameGeometry.for_frame(bad, "letterbox")


class MediaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.frame = np.zeros((36, 64, 3), np.uint8)
        self.source = self.root / "clip.mp4"
        self.source.touch()
        self.output = self.root / "output.mp4"
        self.output.write_bytes(b"existing")
        self.result = (self.frame, {"mode": "NO_DETECTION", "offset_cm": None}, 25.)
        mocked = patch.object(infer, "ADASInferencePipeline")
        self.engine = mocked.start()
        self.addCleanup(mocked.stop)
        self.engine.return_value.process_image.return_value = self.result

    def test_image_selection_and_decode_errors(self):
        output = self.root / "images"
        with self.assertRaises(FileNotFoundError):
            infer.run_batch_inference(self.root / "missing", output)
        with self.assertRaisesRegex(ValueError, "No matching"):
            infer.run_batch_inference(self.root, output)
        bad = self.root / "idd_lite_invalid.png"
        bad.touch()
        with self.assertRaisesRegex(ValueError, "No matching"):
            infer.run_batch_inference(bad, output, bdd_only=True)
        with self.assertRaisesRegex(ValueError, "positive"):
            infer.run_batch_inference(bad, output, max_samples=0)
        with self.assertRaisesRegex(ValueError, "separate"):
            infer.run_batch_inference(self.root, self.root)
        with self.assertRaisesRegex(OSError, "decode"):
            infer.run_batch_inference(bad, output)
        self.engine.assert_not_called()
        self.assertFalse(output.exists())

    def test_failed_image_write_preserves_existing_file(self):
        source = self.root / "input.png"
        self.assertTrue(cv2.imwrite(str(source), self.frame))
        out = self.root / "hud_input.png"
        out.write_bytes(b"existing")
        with patch.object(cv2, "imwrite", return_value=False), self.assertRaises(OSError):
            infer.run_batch_inference(source, self.root)
        self.assertEqual(out.read_bytes(), b"existing")

    def test_video_input_validation(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for parse in (infer.main, run_pipeline.parse_args):
                for flags in (["--smooth", "nan"], ["--samples", "0"], ["--resize-mode", "invalid"]):
                    with self.assertRaises(SystemExit) as failure:
                        parse(flags)
                    self.assertEqual(failure.exception.code, 2)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            infer.run_video_inference(self.source, self.source)
        with self.assertRaises(FileNotFoundError):
            infer.run_video_inference(self.root / "missing", self.output)
        for alpha in (-.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                infer.run_video_inference(self.source, self.output, ema_alpha=alpha)
        self.engine.assert_not_called()

    def capture(self, frames=1, fps=25., opened=True):
        cap = MagicMock()
        cap.isOpened.return_value = opened
        cap.get.side_effect = lambda key: fps if key == cv2.CAP_PROP_FPS else frames
        cap.read.side_effect = [(True, self.frame)] * frames + [(False, None)]
        return cap

    def test_trace_requires_new_jsonl_and_video(self):
        trace = self.root / "existing.jsonl"
        trace.write_text("original")
        for path in [trace, self.root / "wrong.csv"]:
            with self.assertRaisesRegex(ValueError, "new .jsonl"):
                infer.run_video_inference(self.source, self.output, decision_trace=path)
        self.assertEqual(trace.read_text(), "original")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            infer.main(["--decision-trace",str(trace)])
        self.engine.assert_not_called()

    def test_bad_capture_released(self):
        odd = self.capture()
        odd.read.side_effect = [(True, self.frame[:, :-1])]
        for cap in (self.capture(opened=False), self.capture(0), self.capture(fps=0),
                    self.capture(fps=float("nan")), self.capture(fps=-1), odd):
            with patch.object(cv2, "VideoCapture", return_value=cap), self.assertRaises((OSError, ValueError)):
                infer.run_video_inference(self.source, self.output)
            cap.release.assert_called_once()
        self.engine.assert_not_called()

    def test_failed_video_never_published_and_handles_released(self):
        for issue in ("writer", "model", "write", "size", "truncated", "unreadable_output", "short_output"):
            cap, writer, decoded = self.capture(2), MagicMock(), self.capture(2)
            writer.isOpened.return_value = issue != "writer"
            if issue == "write":
                writer.write.side_effect = OSError("write failed")
            if issue == "size":
                cap.read.side_effect = [(True, self.frame), (True, self.frame[:, :-2])]
            if issue == "truncated":
                cap.read.side_effect = [(True, self.frame), (False, None)]
            if issue == "unreadable_output":
                decoded.isOpened.return_value = False
            if issue == "short_output":
                decoded = self.capture(1)
            self.engine.return_value.process_image.side_effect = RuntimeError("model") if issue == "model" else None
            log = io.StringIO()
            with self.subTest(issue=issue), patch.object(cv2, "VideoCapture", side_effect=[cap, decoded]), \
                    patch.object(cv2, "VideoWriter", return_value=writer), contextlib.redirect_stdout(log), \
                    self.assertRaises((OSError, ValueError, RuntimeError)):
                infer.run_video_inference(self.source, self.output)
            cap.release.assert_called_once()
            writer.release.assert_called_once()
            if issue.endswith("_output"):
                decoded.release.assert_called_once()
            self.assertNotIn("saved", log.getvalue())
            self.assertEqual(self.output.read_bytes(), b"existing")
            self.assertFalse(list(self.root.glob(".hud-*")))


if __name__ == "__main__":
    unittest.main()
