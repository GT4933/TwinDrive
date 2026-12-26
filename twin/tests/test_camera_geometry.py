"""HC1/HC2 camera settings, trajectory reference and source projection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from twin.src import infer
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.utils.camera_geometry import CameraGeometry


class CameraTests(unittest.TestCase):
    def test_example_preserves_defaults(self):
        profile = CameraGeometry.from_json(Path(__file__).parents[1] / "camera_geometry.example.json")
        self.assertEqual(profile, CameraGeometry())
        for w, h in ((640, 360), (480, 360), (203, 360), (1280, 720)):
            g = profile.resolve(w, h)
            self.assertEqual(g.center_x, w // 2)
            self.assertEqual(g.horizon_y, .4 * h)
            self.assertEqual(g.half_lane_px_bottom, 125 * w / 640)
            self.assertAlmostEqual(g.cm_per_pixel, 1.5 * 640 / w)

    def test_invalid_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            for payload in ('[]', '{"typo": 1}', '{"reference_width": true}',
                            '{"camera_center_x": 640}', '{"camera_center_x": -1}',
                            '{"horizon_y": 359}', '{"horizon_y": NaN}',
                            '{"nominal_lane_width_cm": 0}', '{"lane_width_bottom_px": 700}'):
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    path.write_text(payload)
                    CameraGeometry.from_json(path)

    def test_custom_dimensions_and_lane_scale(self):
        g = CameraGeometry(reference_width=1280, reference_height=720, camera_center_x=610.5,
                           horizon_y=260, lane_width_bottom_px=400, nominal_lane_width_cm=360)
        engine = TrajectoryEngine(camera_geometry=g)
        self.assertEqual((engine.cam_center_x, engine.horizon_y), (305, 130))
        self.assertEqual((engine.half_lane_px_bottom, engine.cm_per_pixel), (100, 1.8))

    def test_shifted_fallback_and_corridor(self):
        road = np.zeros((360, 640), np.uint8)
        road[200:, 100:220] = 1
        blank = np.zeros_like(road)
        shifted = TrajectoryEngine(camera_geometry=CameraGeometry(camera_center_x=160))
        self.assertIsNone(TrajectoryEngine().process_frame(road, blank)["offset_cm"])
        for ego, expected in ((None, "UNMARKED_CORRIDOR_FALLBACK"), (road, "EGO_LANE_FALLBACK")):
            result = shifted.process_frame(road, blank, ego)
            self.assertEqual(result["mode"], expected)
            self.assertEqual(result["direction"], "CENTER")
            self.assertEqual(result["calibration_status"], "uncalibrated")
        self.assertEqual(shifted.process_frame(blank, blank)["camera_center_x"], 160)

    def test_paired_boundaries_use_shifted_axis(self):
        road = np.ones((360, 640), np.uint8)
        lane = np.zeros_like(road)
        lane[270:340, [80, 280]] = 1
        engine = TrajectoryEngine(camera_geometry=CameraGeometry(camera_center_x=160))
        result = engine.process_frame(road, lane)
        self.assertEqual(result["width_source"], "paired")
        self.assertEqual(result["direction"], "RIGHT")
        self.assertAlmostEqual(result["lane_center_x"], 180)

    def test_hud_follows_profile_across_content_changes(self):
        class Region(torch.nn.Module):
            def forward(self, x):
                road = torch.ones_like(x[:, :1])
                ego = -road
                ego[:, :, :, 200:440] = 1
                return road, -road, ego

        profile = CameraGeometry(camera_center_x=290.25)
        with patch.object(infer, "load_model", return_value=(Region(), "v2lf")):
            pipeline = infer.ADASInferencePipeline(device="cpu", camera_geometry=profile)
        for w, h in ((800, 600), (960, 360), (640, 360)):
            with patch.object(cv2, "circle", wraps=cv2.circle) as circles:
                _, data, _ = pipeline.process_image(np.zeros((h, w, 3), np.uint8))
            x = (290.25 + .5) * w / 640 - .5
            self.assertAlmostEqual(data["camera_center_x"], x)
            self.assertEqual(data["direction"], "RIGHT")
            self.assertEqual(circles.call_args_list[0].args[1], (round(x), round(data["ref_y"])))
