"""Opt-in I7 checks. From project/ run python -B -m unittest -v twin.tests.inference_regression."""
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

from twin.src import infer, evaluate
from src.utils.checkpoints import REFERENCE
from src.utils.dataset import TwinLiteNetDataset
from src.utils.evaluation import evaluate_batches, evaluation_loader, selection_score

RUN_ID = "b5c69fe5b30f451fb9640db2cc395426"
CHECKPOINT_SHA = "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6"
MANIFEST_SHA = "2e98ade5173dcd84a03e6c719c4a3ca943070a20e922d61fa1dcc246c079a372"
VAL = infer.DATA_ROOT / "val"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ObservedPipeline(infer.ADASInferencePipeline):
    """Inspect the prediction used by process_image without a second forward pass."""
    def predict(self, frame):
        self.last = super().predict(frame)
        return self.last


class ExperimentA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if digest(REFERENCE) != CHECKPOINT_SHA or digest(infer.DATA_ROOT / "manifest.json") != MANIFEST_SHA:
            raise AssertionError("Expected the g3 Experiment A checkpoint and processed data manifest")
        cls.checkpoint = torch.load(REFERENCE, map_location="cpu", weights_only=True)
        torch.set_num_threads(1)

    def check_frame(self, source, hud, data, fps):
        h, w = source.shape[:2]
        self.assertEqual(hud.shape, source.shape)
        self.assertEqual(hud.dtype, np.uint8)
        self.assertFalse(np.array_equal(hud, source))
        self.assertTrue(math.isfinite(fps) and fps > 0)
        self.assertEqual(data["coordinate_space"], "source")
        self.assertEqual(data["source_size"], (w, h))
        self.assertEqual(data["geometry"].source_size, (w, h))
        if data["mode"] in ("NO_DETECTION", "DRIVABLE_AREA_ONLY"):
            self.assertEqual(data["direction"], "UNKNOWN")
            if data["guidance_rejection"] is not None:
                self.assertEqual(data["mode"], "DRIVABLE_AREA_ONLY")
                self.assertIn(data["guidance_rejection"], {
                    "disconnected_corridor", "narrow_target", "shallow_corridor",
                    "corridor_conflict", "pending_transition",
                })
            else:
                self.assertIn("road", data["fallback_rejections"])
            for key in ("offset_cm", "ref_y", "lane_center_x", "left_x", "left_y", "right_x", "right_y"):
                self.assertIsNone(data[key])
        else:
            self.assertIn(data["direction"], ("LEFT", "CENTER", "RIGHT"))
            self.assertTrue(abs(data["offset_normalized"]) <= 1.5)
            if data["offset_cm"] is not None:
                self.assertAlmostEqual(data["offset_cm"], abs(data["offset_px"]) * 375 / data["measurement_width_px"])
            else:
                self.assertIsNotNone(data["offset_unavailable_reason"])
            self.assertTrue(0 <= data["ref_y"] < h and 0 <= data["lane_center_x"] < w)
        for side in ("left", "right"):
            x, y = data[side + "_x"], data[side + "_y"]
            self.assertEqual(x is None, y is None)
            if x is not None:
                self.assertEqual(x.shape, y.shape)
                self.assertTrue(((0 <= x) & (x < w) & (0 <= y) & (y < h)).all())

    def test_full_validation(self):
        """Strict parity on the reference CUDA stack, including the last short batch."""
        self.assertTrue(torch.cuda.is_available(), "Exact Experiment A comparison requires its CUDA environment")
        ck = self.checkpoint
        self.assertEqual(ck["run_id"], RUN_ID)
        self.assertTrue(ck["done"])
        self.assertEqual(ck["progress"]["updates"], 5480)
        self.assertEqual(ck["progress"]["best_update"], 5480)
        device = torch.device("cuda")
        model, transform, binary = evaluate.build_model("v2lf", REFERENCE, device)
        dataset = TwinLiteNetDataset(VAL, is_train=False, transform=transform, with_ego=True)
        self.assertEqual(len(set(dataset.filenames)), 658)
        loader = evaluation_loader(dataset, device, 8, 0)
        pipeline = ObservedPipeline()
        self.assertEqual(pipeline.arch, "v2lf")
        self.assertTrue(pipeline.use_ego)
        self.assertFalse(pipeline.model.training)
        self.assertEqual(pipeline.device.type, "cuda")
        for key, value in pipeline.model.state_dict().items():
            self.assertTrue(torch.equal(value.cpu(), ck["model_state_dict"][key]), key)

        modes = {False: Counter(), True: Counter()}
        bdd_modes = Counter()
        bdd_empty_activations = []
        domains = Counter()
        index = 0

        def record_input(module, args):
            self.assertFalse(module.training or torch.is_autocast_enabled("cuda"))
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(args[0].dtype, torch.float32)
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "ieee")
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
            pipeline.last_input = args[0]

        def compare_batch(module, args, outputs):
            nonlocal index
            reference = torch.stack([torch.sigmoid(head[:, 0]) for head in outputs], dim=1).cpu().numpy()
            for i, probabilities in enumerate(reference):
                name = dataset.filenames[index]
                domains[name.split("_")[0]] += 1
                frame = cv2.imread(str(Path(dataset.img_dir) / name))
                self.assertEqual(frame.shape, (360, 640, 3), name)
                before = frame.copy()
                for enabled in (False, True):
                    pipeline.use_ego = enabled
                    hud, data, fps = pipeline.process_image(frame)
                    pred = pipeline.last
                    self.assertTrue(torch.equal(pipeline.last_input[0], args[0][i]), name)
                    self.assertTrue(np.array_equal(frame, before), name)
                    self.check_frame(frame, hud, data, fps)
                    modes[enabled][data["mode"]] += 1
                    if enabled and name.startswith("bdd100k_"):
                        bdd_modes[data["mode"]] += 1
                        if data["mode"] == "EGO_LANE_FALLBACK":
                            target = cv2.imread(str(VAL / "masks_ego" / name), cv2.IMREAD_GRAYSCALE)
                            self.assertIsNotNone(target, name)
                            if not target.any():
                                bdd_empty_activations.append(name)
                    if data["mode"] in ("EGO_LANE_FALLBACK", "UNMARKED_CORRIDOR_FALLBACK"):
                        mask = pred.constrained_ego_mask if data["mode"] == "EGO_LANE_FALLBACK" else pred.road_mask
                        self.assertEqual(mask[round(data["ref_y"]), round(data["lane_center_x"])], 1, name)
                        self.assertIsNone(data["offset_cm"], name)
                        self.assertEqual(data["offset_unavailable_reason"], "region_centroid")
                    elif data["mode"] == "LANE_GUIDANCE":
                        self.assertIsNone(data["lane_rejection"])
                        self.assertEqual(pred.road_mask[round(data["ref_y"]), round(data["lane_center_x"])], 1, name)
                        self.assertLessEqual(abs(data["offset_normalized"]), .75, name)
                    else:
                        self.assertEqual(data["mode"] == "DRIVABLE_AREA_ONLY", bool(pred.road_mask.any()), name)
                    self.assertEqual(pred.geometry.padding, (0, 0, 0, 0))
                    for prob, mask, expected in zip(
                        (pred.road_prob, pred.lane_prob, pred.ego_prob),
                        (pred.road_mask, pred.lane_mask, pred.raw_ego_mask), probabilities, strict=True
                    ):
                        self.assertEqual(prob.dtype, np.float32)
                        self.assertEqual(mask.dtype, np.uint8)
                        self.assertTrue(np.array_equal(prob, expected), f"Probability mismatch on {name}")
                        self.assertTrue(np.array_equal(mask, expected > .5), f"Mask mismatch on {name}")
                    self.assertTrue(np.array_equal(pred.constrained_ego_mask, pred.raw_ego_mask & pred.road_mask))
                index += 1
                if index % 100 == 0:
                    print(f"Compared {index} frames with ego off and on", flush=True)

        with pipeline.model.register_forward_pre_hook(record_input), model.register_forward_hook(compare_batch):
            _, metrics = evaluate_batches(model, loader, device, to_binary=binary)
        self.assertEqual(index, 658)
        self.assertEqual(domains, {"bdd100k": 454, "idd": 204})
        self.assertEqual(len(metrics), 15)
        for key, value in metrics.items():
            self.assertEqual(value, ck["metrics"][key], key)
        self.assertEqual(selection_score(metrics), ck["best_score"])
        print(f"Matched {len(metrics)} metrics, score {selection_score(metrics)}. Modes {modes}", flush=True)
        # R3/R4 snapshot from independent FP32 replay, including shared vetoes.
        self.assertEqual(bdd_modes, {"LANE_GUIDANCE": 86, "EGO_LANE_FALLBACK": 230,
                                     "UNMARKED_CORRIDOR_FALLBACK": 13, "DRIVABLE_AREA_ONLY": 123, "NO_DETECTION": 2})
        self.assertEqual(bdd_empty_activations, ["bdd100k_bf538a51-8782f04d.png"])
        self.assertEqual(modes[True], {"LANE_GUIDANCE": 141, "EGO_LANE_FALLBACK": 343,
                                      "UNMARKED_CORRIDOR_FALLBACK": 18, "DRIVABLE_AREA_ONLY": 154, "NO_DETECTION": 2})
        self.assertEqual(modes[False], {"LANE_GUIDANCE": 135, "UNMARKED_CORRIDOR_FALLBACK": 266,
                                       "DRIVABLE_AREA_ONLY": 255, "NO_DETECTION": 2})
        self.assertEqual(digest(REFERENCE), CHECKPOINT_SHA)

    def test_repeatability_and_geometry(self):
        """Re-run real inputs with both resize modes and a surrounding autocast context."""
        frame = cv2.imread(str(sorted((VAL / "images").glob("bdd*.png"))[0]))
        default = ObservedPipeline(use_ego=True)
        override = ObservedPipeline(weights_path=REFERENCE, arch="v2lf", use_ego=True, resize_mode="stretch")
        for size in ((640, 360), (1920, 1080), (800, 600), (1280, 482), (441, 783), (701, 701)):
            source = cv2.resize(frame, size)
            for engine in (default, override):
                with self.subTest(size=size, mode=engine.resize_mode):
                    hud, data, fps = engine.process_image(source)
                    self.check_frame(source, hud, data, fps)
                    first = engine.last
                    with torch.amp.autocast(engine.device.type):
                        again, repeated, _ = engine.process_image(source)
                        self.assertTrue(torch.is_autocast_enabled(engine.device.type))
                    self.assertEqual(data["mode"], repeated["mode"])
                    self.assertEqual(data["offset_cm"], repeated["offset_cm"])
                    # The dashboard has a live speed readout. Compare only the scene below it.
                    self.assertTrue(np.array_equal(hud[106:], again[106:]))
                    geom = first.geometry
                    if engine.resize_mode == "stretch" or size[0] * 9 == size[1] * 16:
                        self.assertEqual(geom.padding, (0, 0, 0, 0))
                    else:
                        self.assertTrue(any(geom.padding))
                    for key in ("road_prob", "lane_prob", "ego_prob", "road_mask", "lane_mask",
                                "raw_ego_mask", "constrained_ego_mask"):
                        values = getattr(first, key)
                        self.assertTrue(np.array_equal(values, getattr(engine.last, key)), key)
                        self.assertEqual(np.count_nonzero(values), np.count_nonzero(geom.content(values)))
                    self.assertEqual(geom.source_mask(first.road_mask).shape, size[::-1])
            if size[0] * 9 == size[1] * 16:
                for key in ("road_prob", "lane_prob", "ego_prob"):
                    self.assertTrue(np.array_equal(getattr(default.last, key), getattr(override.last, key)))

    def test_cpu_and_custom_thresholds(self):
        """Exercise explicit CPU FP32 weights, a real IDD sample and the all-background boundary."""
        path = sorted((VAL / "images").glob("idd*.png"))[0]
        frame = cv2.imread(str(path))
        cpu = ObservedPipeline(device="cpu", road_thresh=.37, lane_thresh=.68, ego_thresh=.59, use_ego=True)
        self.check_frame(frame, *cpu.process_image(frame))
        pred = cpu.last
        for prob, mask, threshold in [(pred.road_prob, pred.road_mask, .37), (pred.lane_prob, pred.lane_mask, .68),
                                      (pred.ego_prob, pred.raw_ego_mask, .59)]:
            self.assertTrue(np.isfinite(prob).all())
            self.assertTrue(np.array_equal(mask, prob > threshold))
        self.assertTrue(np.array_equal(pred.constrained_ego_mask, pred.raw_ego_mask & pred.road_mask))
        empty = ObservedPipeline(device="cpu", road_thresh=1, lane_thresh=1, ego_thresh=1, use_ego=True)
        hud, data, fps = empty.process_image(frame)
        self.check_frame(frame, hud, data, fps)
        self.assertEqual(data["mode"], "NO_DETECTION")
        self.assertTrue(np.array_equal(hud[106:], frame[106:]))
        for key in ("road_prob", "lane_prob", "ego_prob"):
            self.assertTrue(np.array_equal(getattr(pred, key), getattr(empty.last, key)))

    def cli(self, *args, error=None):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run([sys.executable, "-B", *args], env=env, capture_output=True, text=True)
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertNotIn("Saved to", result.stdout)
            self.assertNotIn("Annotated video saved", result.stdout)
        else:
            self.assertEqual(result.returncode, 0, result.stdout[-1500:] + result.stderr[-1500:])
            self.assertIn(f"run ID {RUN_ID} | update 5480", result.stdout)
        return result.stdout

    def test_cli_images_and_errors(self):
        with tempfile.TemporaryDirectory(prefix="I7 image ") as folder:
            root = Path(folder)
            output = root / "hud output"
            sample = sorted((VAL / "images").glob("bdd*.png"))[0]
            original = cv2.resize(cv2.imread(str(sample)), (811, 601))
            image = root / "bdd frame.png"
            self.assertTrue(cv2.imwrite(str(image), original))
            (root / "idd_lite_invalid.png").touch()
            script = "twin/src/infer.py"
            log = self.cli(script, "--source", root, "--output", output, "--bdd-only", "--random",
                           "--samples", "2", "--use-ego", "--road-thresh", "0.4", "--lane-thresh", "0.6",
                           "--ego-thresh", "0.3", "--weights", REFERENCE)
            self.assertIn("road > 0.4 | lane > 0.6 | ego > 0.3", log)
            result = output / "hud_bdd frame.png"
            self.assertEqual(list(output.iterdir()), [result])
            hud = cv2.imread(str(result))
            self.assertEqual(hud.shape, original.shape)
            self.assertFalse(np.array_equal(hud, original))
            before = digest(result)
            self.cli(script, "--source", root / "idd_lite_invalid.png", "--output", output, error="decode image")
            self.cli(script, "--source", image, "--output", output, "--arch", "v1", "--weights", REFERENCE,
                     error="Requested v1")
            self.assertEqual(digest(result), before)
            self.assertTrue(np.array_equal(cv2.imread(str(image)), original))

    def test_wrapper_video(self):
        """Run the complete demo wrapper including its benchmark, then independently decode its MP4."""
        with tempfile.TemporaryDirectory(prefix="I7 video ") as folder:
            root = Path(folder)
            clip = root / "input clip.mp4"
            paths = [p for prefix in ("bdd", "idd") for p in sorted((VAL / "images").glob(prefix + "*.png"))[:4]]
            self.assertEqual(len(paths), 8)
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 29.97, (800, 600))
            try:
                self.assertTrue(writer.isOpened())
                for path in paths:
                    writer.write(cv2.resize(cv2.imread(str(path)), (800, 600)))
            finally:
                writer.release()
            before = digest(clip)
            log = self.cli("run_pipeline.py", "--mode", "demo", "--video", clip, "--output-dir", root,
                           "--smooth", "0.65", "--use-ego")
            self.assertIn("PIPELINE COMPLETE [SUCCESS]", log)
            self.assertIn("8 real inputs | letterbox", log)
            self.assertIn("Sustained model only", log)
            self.assertIn(CHECKPOINT_SHA, log)
            self.assertIn("8 frames", log)
            self.assertIn("HUD/fallback ego road-constrained | resize letterbox", log)
            self.assertEqual(before, digest(clip))
            output = root / "annotated_hud_video.mp4"
            cap = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(cap.isOpened())
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 29.97, places=3)
                for _ in paths:
                    ok, hud = cap.read()
                    self.assertTrue(ok)
                    self.assertEqual(hud.shape, (600, 800, 3))
                    # Check for the dark HUD panel away from text, allowing for lossy MP4 encoding.
                    self.assertLess(float(hud[87:99, 30:380].mean()), 45)
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()
            self.cli("twin/src/infer.py", "--video", clip, "--output", clip, error="overwrite input")
            self.assertEqual(digest(clip), before)
