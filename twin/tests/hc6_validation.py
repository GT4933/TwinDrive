"""Opt-in calibration checks against local A/LF2 weights and frozen HC3–HC5 records."""
import csv
import json
from collections import Counter
from pathlib import Path
import unittest

import cv2
import numpy as np
import torch

from twin.tests.inference_regression import (CHECKPOINT_SHA, MANIFEST_SHA, REFERENCE, VAL,
                                              ObservedPipeline, digest)
from twin.src.postprocess.trajectory import TrajectoryEngine
from twin.src.utils.camera_geometry import CameraGeometry

ROOT = Path(__file__).resolve().parents[2] / "outputs"
MODELS = {
    "A": (REFERENCE, CHECKPOINT_SHA),
    "LF2": (REFERENCE.parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth",
            "b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7"),
}
ALT = CameraGeometry(nominal_lane_width_cm=300, min_measurement_scale=.8)
FIELDS = dict(mode="mode", direction="direction", lane_center_x="x", ref_y="y",
              offset_normalized="normalized", offset_source="source", width_source="width_source",
              width_ratio="width_ratio", lane_rejection="reason", guidance_rejection="veto",
              offset_cm="offset", offset_unavailable_reason="unavailable",
              measurement_width_px="measurement_width")


class HC6(unittest.TestCase):
    def test_resized_views(self):
        torch.set_num_threads(1)
        profile = CameraGeometry(camera_center_x=297.25, horizon_y=126, lane_width_bottom_px=230,
                                 nominal_lane_width_cm=350)
        files = sorted((VAL / "images").glob("*.png"))[::99]
        for model, (path, sha) in MODELS.items():
            self.assertEqual(digest(path), sha)
            for mode in ("letterbox", "stretch"):
                pipeline = ObservedPipeline(weights_path=path, resize_mode=mode, camera_geometry=profile)
                active = 0
                for size in ((801, 601), (1280, 720), (360, 640), (1024, 320)):
                    for file in files:
                        image = cv2.resize(cv2.imread(str(file)), size)
                        hud, d, _ = pipeline.process_image(image)
                        self.assertEqual(hud.shape, image.shape)
                        self.assertAlmostEqual(d["camera_center_x"], 297.75 * size[0] / 640 - .5)
                        if d["offset_px"] is None:
                            self.assertIsNone(d["offset_cm"])
                            self.assertEqual(d["direction"], "UNKNOWN")
                            continue
                        active += 1
                        self.assertAlmostEqual(d["offset_px"], d["lane_center_x"] - d["camera_center_x"])
                        h = d["geometry"].content_size[1]
                        row = (d["ref_y"] + .5) * h / size[1] - .5
                        scale = max(.15, (row - .35*h) / (.65*h - 1))
                        self.assertAlmostEqual(d["offset_normalized"], d["offset_px"] * 640 / size[0] / (115*scale))
                        if d["offset_cm"] is not None:
                            self.assertAlmostEqual(d["offset_cm"], abs(d["offset_px"]) * 350 / d["measurement_width_px"])
                self.assertGreater(active, 0)
                print(model, mode, "active", active, "of", len(files)*4, flush=True)

    def compare(self, d, row, prefix, alt, counts):
        def expected(key):
            return row[prefix + FIELDS[key]] if prefix else row[key]

        self.assertEqual(d["calibration_status"], "uncalibrated")
        for key in FIELDS:
            if alt and key in ("offset_cm", "offset_unavailable_reason", "measurement_width_px"):
                continue
            actual = d[key]
            if isinstance(actual, (float, np.floating)):
                self.assertAlmostEqual(actual, float(expected(key)), places=8, msg=key)
            else:
                self.assertEqual("" if actual is None else actual, expected(key), key)
        x, y = d["lane_center_x"], d["ref_y"]
        if x is None:
            self.assertIsNone(d["offset_px"])
            self.assertIsNone(d["offset_normalized"])
        else:
            self.assertAlmostEqual(d["offset_px"], x - 320)
            self.assertAlmostEqual(d["offset_normalized"], (x - 320) / (125 * max(.15, (y-144)/215)))
        # 144 + 0.8 * (359 - 144) = 316. This check is independent of the engine.
        if expected("offset_cm") and (not alt or y >= 316):
            self.assertIn(d["offset_source"], ("paired", "nominal", "recent_pair"))
            self.assertIsNone(d["offset_unavailable_reason"])
            self.assertAlmostEqual(d["measurement_width_px"], float(expected("measurement_width_px")))
            self.assertAlmostEqual(d["offset_cm"], float(expected("offset_cm")) * (.8 if alt else 1))
            self.assertAlmostEqual(d["offset_cm"], abs(x-320) * (300 if alt else 375) / d["measurement_width_px"])
            counts["cm"] += 1
        else:
            self.assertIsNone(d["offset_cm"])
            self.assertIsNone(d["measurement_width_px"])
            reason = expected("offset_unavailable_reason")
            if alt and d["mode"] == "LANE_GUIDANCE" and y < 316:
                reason = "outside_measurement_region"
            self.assertEqual(d["offset_unavailable_reason"], reason)
            counts["absent" if x is None else "px"] += 1

    def test_stills(self):
        self.assertTrue(torch.cuda.is_available())
        torch.set_num_threads(1)
        self.assertEqual(digest(VAL.parent / "manifest.json"), MANIFEST_SHA)
        with (ROOT / "hc345/frames.csv").open() as f:
            rows = list(csv.DictReader(f))
        for model, (path, sha) in MODELS.items():
            self.assertEqual(digest(path), sha)
            pipeline = ObservedPipeline(weights_path=path)
            self.assertTrue(pipeline.use_ego)
            other = TrajectoryEngine(camera_geometry=ALT)
            records = [r for r in rows if r["model"] == model and r["lane"] == "50"]
            self.assertEqual(len(records), 658)
            self.assertEqual({r["name"] for r in records}, {p.name for p in (VAL / "images").glob("*.png")})
            counts = [Counter(), Counter()]
            for i, row in enumerate(records):
                frame = cv2.imread(str(VAL / "images" / row["name"]))
                hud, d, _ = pipeline.process_image(frame)
                self.assertEqual(hud.shape, frame.shape)
                p = pipeline.last
                shifted = other.process_frame(p.road_mask, p.lane_mask, p.constrained_ego_mask, p.lane_prob)
                for alt, result in enumerate((d, shifted)):
                    with self.subTest(model=model, image=row["name"], alt=alt):
                        self.compare(result, row, "on_", alt, counts[alt])
                if i % 200 == 0:
                    print(model, i, flush=True)
            print(model, counts, flush=True)

    def test_video(self):
        with (ROOT / "hc345_video/frames.csv").open() as f:
            records = list(csv.DictReader(f))
        rows = {(r["model"], r["clip"], int(r["frame"]), int(r["ego"])): r for r in records}
        self.assertEqual(len(records), 4612)
        self.assertEqual(len(rows), len(records))
        for model in MODELS:
            for stem in ("challenge", "solidWhiteRight", "solidYellowLeft"):
                folder = ROOT / "r345/cache" / f"{model}_{stem}"
                meta = json.loads((folder / "meta.json").read_text())
                self.assertEqual(meta["model"], model)
                self.assertEqual(meta["name"], stem + ".mp4")
                self.assertEqual(digest(ROOT / "r345" / meta["name"]), meta["sha256"])
                engines = [[TrajectoryEngine(ema_alpha=.4, camera_geometry=profile)
                            for _ in range(2)] for profile in (None, ALT)]
                counts = [Counter(), Counter()]
                for i in range(meta["count"]):
                    with np.load(folder / f"{i}.npz") as z:
                        road, ego, _ = np.unpackbits(z["masks"], axis=-1)
                        p = np.zeros(road.shape, np.float32)
                        p.ravel()[z["idx"]] = z["prob"]
                    for enabled in (0, 1):
                        key = model, meta["name"], i, enabled
                        row = rows.pop(key)
                        for alt, group in enumerate(engines):
                            d = group[enabled].process_frame(road, p>.5, road & ego if enabled else None, p)
                            with self.subTest(frame=key, alt=alt):
                                self.compare(d, row, "", alt, counts[alt])
                print(model, stem, counts, flush=True)
        self.assertFalse(rows)
