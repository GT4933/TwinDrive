import os
import sys
import time
import argparse
import json
from contextlib import ExitStack
from collections import Counter
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
import torch

# Add project root and base_paper paths for module resolution
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in [ROOT, os.path.join(ROOT, "twin"), os.path.join(ROOT, "base_paper")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.postprocess.trajectory import TrajectoryEngine
from src.utils.camera_geometry import CameraGeometry
from src.utils.checkpoints import load_model
from src.utils.dataset import validation_transform
from src.utils.inference_precision import AmpForward
from src.utils.evaluation import check_logits, fp32_evaluation
from src.utils.hud_status import draw_panel, guidance_status, offset_label
from src.utils.frame_geometry import FrameGeometry, validate_frame
from src.utils.inference_io import check_destination, save_image, select_images, staged_output, verify_video
from src.utils.video_io import VideoIO, add_video_options
from src.utils.inference_options import (DEFAULT_RESIZE, DEFAULT_SMOOTHING, DEFAULT_THRESHOLD, RESIZE_MODES, inference_threads,
                                         add_inference_arguments, positive_samples, validate_smoothing,
                                         validate_threshold)
from src.utils.split_data import ROOT as DATA_ROOT, SIZE
from src.utils.inference_input import RGBNormalizer, prepare_rgb, prepare_tensor, transfer


@dataclass(frozen=True)
class SegmentationPrediction:
    """Model-resolution foreground probabilities and binary masks before trajectory fitting."""
    road_prob: np.ndarray
    lane_prob: np.ndarray
    ego_prob: Optional[np.ndarray]
    road_mask: np.ndarray
    lane_mask: np.ndarray
    raw_ego_mask: Optional[np.ndarray]
    constrained_ego_mask: Optional[np.ndarray]
    fps: float
    geometry: FrameGeometry


class HUDVisualizer:
    """Renders semi-transparent drivable area, dynamic trajectory lines, and live telemetry text."""
    def __init__(self, alpha=0.45):
        self.alpha = alpha
        self._green = None

    @staticmethod
    def _mask(mask):
        return mask if mask.dtype == np.uint8 else np.greater(mask, 0, out=np.empty(mask.shape, np.uint8))

    def draw_hud(self, frame, drivable_mask, lane_mask, trajectory_data, fps=0.0, ego_mask=None):
        overlay = frame.copy()
        # Preserve OpenCV's half-integer rounding for the variable road alpha.
        # Only the immutable color is reused. The returned frame owns its pixels.
        road = self._mask(drivable_mask)
        x, y, w, h = cv2.boundingRect(road)
        if w and h:
            if self._green is None or self._green.shape != frame.shape:
                self._green = np.full(frame.shape, (0, 210, 80), dtype=np.uint8)
            roi = np.s_[y:y+h, x:x+w]
            tinted = cv2.addWeighted(self._green[roi], self.alpha, frame[roi], 1., 0)
            cv2.copyTo(tinted, road[roi], overlay[roi])

        # For uint8 BGR these fixed tints are exact saturating increments:
        # 0.5 * (200,90,0) and 0.75 * (0,0,255), rounded to the nearest byte.
        if ego_mask is not None:
            cv2.add(overlay, (100, 45, 0), dst=overlay, mask=self._mask(ego_mask))
        cv2.add(overlay, (0, 0, 191), dst=overlay, mask=self._mask(lane_mask))

        # 3. Draw fitted trajectory polynomial curves
        left_x, left_y = trajectory_data["left_x"], trajectory_data["left_y"]
        right_x, right_y = trajectory_data["right_x"], trajectory_data["right_y"]

        boundary_color = (255, 255, 0) if trajectory_data["mode"] == "LANE_GUIDANCE" else (78, 196, 255)
        if left_x is not None and left_y is not None:
            pts_left = np.array([np.transpose(np.vstack([left_x, left_y]))], dtype=np.int32)
            cv2.polylines(overlay, pts_left, isClosed=False, color=boundary_color, thickness=4)

        if right_x is not None and right_y is not None:
            pts_right = np.array([np.transpose(np.vstack([right_x, right_y]))], dtype=np.int32)
            cv2.polylines(overlay, pts_right, isClosed=False, color=boundary_color, thickness=4)

        # Place both anchors at the row used for the offset measurement.
        if trajectory_data["lane_center_x"] is not None:
            y = round(trajectory_data["ref_y"])
            camera = (round(trajectory_data["camera_center_x"]), y)
            target = (round(trajectory_data["lane_center_x"]), y)
            cv2.circle(overlay, camera, 8, (0, 0, 255), -1)
            cv2.circle(overlay, target, 8, (0, 255, 0), -1)
            cv2.line(overlay, camera, target, (0, 255, 255), 3)

        draw_panel(overlay, trajectory_data, fps)
        return overlay


class ADASInferencePipeline:
    """Executes end-to-end model inference, trajectory post-processing, and HUD generation."""
    profile = None

    def __init__(self, weights_path=None, device=None, lane_thresh=DEFAULT_THRESHOLD, ema_alpha=0.0,
                 use_ego=None, arch="auto", *, road_thresh=DEFAULT_THRESHOLD, ego_thresh=DEFAULT_THRESHOLD,
                 resize_mode=DEFAULT_RESIZE, fallback_policy=None, temporal=None, camera_geometry=None,
                 warmup=10, metadata=None, legacy_v3=False, diagnostics=False, stable_promotion=False,
                 reliable_guidance=False, benchmark_amp=False):
        if resize_mode not in RESIZE_MODES:
            raise ValueError(f"Unknown resize mode {resize_mode!r}")
        ema_alpha = validate_smoothing(ema_alpha)
        self.resize_mode = resize_mode
        self.road_thresh = validate_threshold(road_thresh)
        self.lane_thresh = validate_threshold(lane_thresh)
        self.ego_thresh = validate_threshold(ego_thresh)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        precision = "AMP-FP16" if benchmark_amp else "FP32"
        print(f"Initializing ADAS pipeline on {self.device} ({precision})")
        opts = {} if metadata is None else {"metadata": metadata}
        self.model, self.arch = load_model(arch, weights_path, self.device, **opts)
        if benchmark_amp:
            self.model = AmpForward(self.model).eval()
        self.use_ego = self.arch == "v2lf" if use_ego is None else use_ego
        ego_mode = "road-constrained" if self.use_ego else "off"
        if self.arch in ("v1", "base"):
            ego_mode = "unavailable"
        print(f"Inference thresholds | road > {self.road_thresh} | lane > {self.lane_thresh} "
              f"| ego > {self.ego_thresh} | HUD/fallback ego {ego_mode} | resize {resize_mode}")
        self.transform = RGBNormalizer(validation_transform(base=self.arch == "base"))

        # Warm up the same precision and kernels used for measured frames.
        with torch.inference_mode(), fp32_evaluation(self.device):
            dummy = torch.zeros(1, 3, SIZE[1], SIZE[0], device=self.device, dtype=torch.float32)
            for _ in range(warmup):
                outputs = self.model(dummy)
            check_logits(outputs, "inference warm-up")
        self._sync()
        self.trajectory_engine = TrajectoryEngine(image_shape=SIZE, ema_alpha=ema_alpha,
                                                  fallback_policy=fallback_policy, temporal=temporal,
                                                  camera_geometry=camera_geometry, legacy_v3=legacy_v3,
                                                  diagnostics=diagnostics, stable_promotion=stable_promotion,
                                                  reliable_guidance=reliable_guidance)
        self.hud_visualizer = HUDVisualizer()

    def _sync(self):
        """CUDA runs asynchronously; wait for queued GPU work so timings measure real compute."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _probabilities(outputs):
        # Pack after forward only. Preserve the separate model outputs and reject
        # non-finite values before sigmoid can hide infinities.
        if all(x.ndim == 4 and x.shape[1] == 1 and x.dtype == torch.float32 for x in outputs):
            packed = torch.cat(outputs, dim=1)
            check_logits((packed,), "inference frame")
            return torch.sigmoid(packed)[0].cpu().numpy()
        check_logits(outputs, "inference frame")
        return [((torch.softmax(x, dim=1)[0, 1] if x.shape[1] > 1 else torch.sigmoid(x)[0, 0])
                 .cpu().numpy()) for x in outputs]

    @torch.inference_mode()
    def predict(self, bgr_image) -> SegmentationPrediction:
        """Predict all available heads without rendering or advancing trajectory smoothing."""
        geometry, rgb = prepare_rgb(bgr_image, self.resize_mode)
        tensor_img = transfer(prepare_tensor(rgb, self.transform), self.device)

        with fp32_evaluation(self.device):
            self._sync()
            start_time = time.perf_counter()
            outputs = self.model(tensor_img)
            self._sync()
            inference_time = time.perf_counter() - start_time
            if self.profile:
                self.profile.forward(start_time, inference_time)
            probs = self._probabilities(outputs)
        fps = 1.0 / max(inference_time, 1e-5)

        road_prob, lane_prob = probs[:2]
        ego_prob = probs[2] if len(probs) > 2 else None
        if geometry.content_size != SIZE:
            # Padding has no source pixels, even if the model assigns it high confidence.
            left, top, right, bottom = geometry.padding
            for prob in probs:
                prob[:top] = prob[SIZE[1]-bottom:] = 0
                prob[:, :left] = prob[:, SIZE[0]-right:] = 0
        road_mask = np.greater(road_prob, self.road_thresh, out=np.empty(road_prob.shape, np.uint8))
        lane_mask = np.greater(lane_prob, self.lane_thresh, out=np.empty(lane_prob.shape, np.uint8))
        raw_ego_mask = constrained_ego_mask = None
        if ego_prob is not None:
            raw_ego_mask = np.greater(ego_prob, self.ego_thresh, out=np.empty(ego_prob.shape, np.uint8))
            constrained_ego_mask = raw_ego_mask & road_mask
        return SegmentationPrediction(
            road_prob=road_prob, lane_prob=lane_prob, ego_prob=ego_prob,
            road_mask=road_mask, lane_mask=lane_mask, raw_ego_mask=raw_ego_mask,
            constrained_ego_mask=constrained_ego_mask, fps=fps, geometry=geometry,
        )

    def analyze(self, bgr_image):
        """Advance guidance once, without preparing display masks or rendering."""
        if self.profile:
            self.profile.begin()
        prediction = self.predict(bgr_image)
        if self.profile:
            self.profile.mark("segmentation")
        geometry = prediction.geometry
        engine = self.trajectory_engine
        if geometry.content_size != (engine.W, engine.H):
            self.trajectory_engine = TrajectoryEngine(image_shape=geometry.content_size, ema_alpha=engine.ema_alpha,
                                                      fallback_policy=engine.fallback_policy, temporal=engine.temporal,
                                                      camera_geometry=engine.camera_geometry, legacy_v3=engine.legacy_v3,
                                                      diagnostics=engine.diagnostics,
                                                      stable_promotion=engine.stable_promotion,
                                                      reliable_guidance=engine.reliable_guidance)
        ego_mask = prediction.constrained_ego_mask if self.use_ego else None
        if self.profile:
            self.profile.observe(self.trajectory_engine)
        fitted = self.trajectory_engine.process_frame(
            geometry.content(prediction.road_mask), geometry.content(prediction.lane_mask),
            geometry.content(ego_mask), lane_prob=geometry.content(prediction.lane_prob)
        )
        if self.profile:
            self.profile.mark("trajectory")
        trajectory_data = geometry.source_trajectory(fitted)
        trajectory_data.update(guidance_status(trajectory_data))
        if self.profile:
            self.profile.mark("guidance_mapping")
        return prediction, trajectory_data

    def process_image(self, bgr_image):
        prediction, trajectory_data = self.analyze(bgr_image)
        geometry = prediction.geometry
        road = geometry.source_mask(prediction.road_mask)
        lane = geometry.source_mask(prediction.lane_mask)
        ego = geometry.source_mask(prediction.constrained_ego_mask if self.use_ego else None)
        if self.profile:
            self.profile.mark("mask_mapping")
        hud_frame = self.hud_visualizer.draw_hud(
            bgr_image, road, lane, trajectory_data, fps=prediction.fps, ego_mask=ego
        )
        if self.profile:
            self.profile.mark("hud")
        return hud_frame, trajectory_data, prediction.fps


def run_batch_inference(
    source_dir=str(DATA_ROOT / "val/images"),
    output_dir="twin/outputs/predictions",
    max_samples=10,
    random_sample=False,
    bdd_only=False,
    lane_thresh=DEFAULT_THRESHOLD,
    weights_path=None,
    use_ego=None,
    arch="auto",
    *,
    road_thresh=DEFAULT_THRESHOLD,
    ego_thresh=DEFAULT_THRESHOLD,
    resize_mode=DEFAULT_RESIZE,
    camera_geometry=None,
    reliable_guidance=False,
):
    """Run selected images independently, failing on any unreadable input or unsuccessful write."""
    output = Path(output_dir)
    paths = select_images(Path(source_dir), output, max_samples, random_sample, bdd_only)
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"Expected an output directory at '{output}'")

    pipeline = None
    elapsed_ms = 0.0
    for index, path in enumerate(paths, 1):
        target = output / f"hud_{path.name}"
        check_destination(path, target)
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Could not decode image '{path}'")
        if pipeline is None:
            pipeline = ADASInferencePipeline(weights_path=weights_path, use_ego=use_ego, arch=arch,
                                             road_thresh=road_thresh, lane_thresh=lane_thresh,
                                             ego_thresh=ego_thresh, resize_mode=resize_mode,
                                             camera_geometry=camera_geometry, reliable_guidance=reliable_guidance)
        annotated, data, fps = pipeline.process_image(image)
        save_image(target, annotated)
        elapsed_ms += 1000.0 / fps
        offset = offset_label(data)
        print(f"[{index:02d}/{len(paths):02d}] Processed '{path.name}' | Model: {fps:.1f} FPS | "
              f"Mode: {data['mode']} | {data['guidance_source']} | Fit confidence {data['guidance_confidence']} | "
              f"{offset} | {data['guidance_detail']} | {data['calibration_status']} -> Saved to '{target}'")

    mean_ms = elapsed_ms / len(paths)
    print(f"Model-only latency: {mean_ms:.2f} ms/frame mean (~{1000.0 / mean_ms:.0f} FPS), "
          f"batch 1, fp32, {pipeline.device}")


def run_video_inference(video_path, output_path, weights_path=None, lane_thresh=DEFAULT_THRESHOLD,
                        ema_alpha=DEFAULT_SMOOTHING, use_ego=None, arch="auto", *,
                        road_thresh=DEFAULT_THRESHOLD, ego_thresh=DEFAULT_THRESHOLD, resize_mode=DEFAULT_RESIZE,
                        camera_geometry=None, decision_trace=None, stable_promotion=False,
                        reliable_guidance=False, decode_depth=0, encode_depth=0):
    """Write a constant-size MP4 and verify the decoded output before publishing it."""
    source, target = Path(video_path), Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing video file '{source}'")
    check_destination(source, target)
    if target.suffix.lower() != ".mp4":
        raise ValueError("Video output must be an .mp4 file")
    ema_alpha = validate_smoothing(ema_alpha)

    def create_pipeline():
        return ADASInferencePipeline(
            weights_path=weights_path, ema_alpha=ema_alpha, temporal=True, use_ego=use_ego,
            arch=arch, road_thresh=road_thresh, lane_thresh=lane_thresh, ego_thresh=ego_thresh,
            resize_mode=resize_mode, camera_geometry=camera_geometry,
            diagnostics=decision_trace is not None, stable_promotion=stable_promotion,
            reliable_guidance=reliable_guidance,
        )

    with ExitStack() as stack:
        staged = stack.enter_context(staged_output(target))
        trace = None
        if decision_trace is not None:
            path = Path(decision_trace)
            if path.suffix.lower() != ".jsonl" or path.exists():
                raise ValueError("Decision trace requires a new .jsonl file")
            temp = stack.enter_context(staged_output(path))
            trace = stack.enter_context(temp.open("x", encoding="utf-8"))
        count, elapsed_ms, modes, size, fps_in = process_stream(
            source, create_pipeline, staged, trace=trace, decode_depth=decode_depth, encode_depth=encode_depth)
        verify_video(staged, size, fps_in, count)

    mean_ms = elapsed_ms / count
    print(f"{count} frames | model-only latency {mean_ms:.2f} ms/frame (~{1000.0 / mean_ms:.0f} FPS)")
    print("Modes: " + ", ".join(f"{m} {n}" for m, n in modes.items()))
    print(f"Annotated video saved to '{target}'")


def process_stream(source, create_pipeline, staged=None, *, headless=False, profile=None, trace=None,
                   decode_depth=0, encode_depth=0):
    """Ordered inference with optional overlapped I/O. Caller verifies after release."""
    if headless and staged is not None:
        raise ValueError("Headless processing cannot write video")
    if encode_depth and staged is None:
        raise ValueError("An encode queue requires video output")
    count, elapsed_ms, modes = 0, 0.0, Counter()
    with ExitStack() as stack:
        io = VideoIO(stack, source, decode_depth, encode_depth, profile)
        fps_in, expected = io.fps, io.expected
        while True:
            frame_start, decoded, ok, frame = io.read()
            received = time.perf_counter()
            if not ok or frame is None:
                if not count:
                    raise OSError(f"No decodable frames in '{source}'")
                if ok:
                    raise OSError(f"Invalid frame {count + 1} in '{source}'")
                break
            validate_frame(frame)
            if not count:
                size = frame.shape[:2][::-1]
                if staged is not None and any(n % 2 for n in size):
                    raise ValueError(f"MP4 requires even frame dimensions to avoid cropping, got {size}")
                pipeline = create_pipeline()
                if staged is not None:
                    io.open_writer(staged, size)
            if frame.shape[:2][::-1] != size:
                raise ValueError(f"Frame size changed at frame {count + 1} in '{source}'")
            if headless:
                prediction, data = pipeline.analyze(frame)
                fps = prediction.fps
            else:
                annotated, data, fps = pipeline.process_image(frame)
                validate_frame(annotated)
                if annotated.shape != frame.shape:
                    raise ValueError(f"HUD size changed at frame {count + 1}")
            if trace is not None:
                record = dict(frame=count, content_size=data["geometry"].content_size,
                              direction=data["direction"], offset=data["offset_normalized"],
                              **data["diagnostics"])
                trace.write(json.dumps(record, allow_nan=False)+"\n")
            if staged is not None:
                io.write(annotated, count, frame_start)
            if profile:
                if decode_depth:
                    profile.row["decode_queue"] = (received-decoded)*1000
                profile.finish(data, decoded-frame_start, time.perf_counter() - frame_start)
            elapsed_ms += 1000.0 / fps
            modes[data["mode"]] += 1
            count += 1
        io.drain()
        if math.isfinite(expected) and expected > 0 and count != round(expected):
            raise OSError(f"Decoded {count} frames from '{source}', expected {expected:g}")
    return count, elapsed_ms, modes, size, fps_in


def main(argv=None):
    parser = argparse.ArgumentParser(description="TwinDrive Real-Time ADAS Telemetry Engine")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=str, default=str(DATA_ROOT / "val/images"))
    parser.add_argument("--output", type=str, default="twin/outputs/predictions")
    parser.add_argument("--samples", type=positive_samples, default=10)
    parser.add_argument("--random", action="store_true", help="Sample images randomly rather than alphabetically")
    parser.add_argument("--bdd-only", action="store_true", help="Filter for BDD100K images (exclude IDD Lite)")
    add_inference_arguments(parser)
    add_video_options(parser)
    parser.add_argument("--weights", help="Explicit checkpoint (auto/v2lf default: g3 Experiment A)")
    inputs.add_argument("--video", type=str, default=None, help="Process a video file instead of images")
    parser.add_argument("--decision-trace", type=Path, help="Write video decisions to a new JSONL file")
    parser.add_argument("--er-guidance", action="store_true",
                        help="Use experimental ER corridor checks, stable promotion and transition recovery")
    parser.add_argument("--stable-promotion", action="store_true",
                        help="Confirm marginal lane fits for an extra frame during ego fallback")
    parser.add_argument("--arch", choices=["v1", "v2", "v2lf", "base", "auto"], default="auto",
                        help="Model architecture (default: auto-detected from weights)")

    args = parser.parse_args(argv)
    if not args.video and (args.decode_depth or args.encode_depth):
        parser.error("Video queues require --video")
    if args.video is None and (args.decision_trace is not None or args.stable_promotion):
        parser.error("--decision-trace and --stable-promotion require --video")
    with inference_threads(args.cpu_threads, "cuda" if torch.cuda.is_available() else "cpu"):
        return run_inference(args)


def run_inference(args):
    options = dict(weights_path=args.weights, use_ego=args.use_ego, arch=args.arch, resize_mode=args.resize_mode,
                   reliable_guidance=args.er_guidance,
                   camera_geometry=CameraGeometry.from_json(args.camera_geometry) if args.camera_geometry else None,
                   road_thresh=args.road_thresh, lane_thresh=args.lane_thresh, ego_thresh=args.ego_thresh)

    if args.video is not None:
        out = args.output if args.output.lower().endswith(".mp4") else os.path.join(args.output, "hud_video.mp4")
        run_video_inference(args.video, out, ema_alpha=args.smooth, decision_trace=args.decision_trace,
                            decode_depth=args.decode_depth, encode_depth=args.encode_depth,
                            stable_promotion=args.stable_promotion, **options)
        return

    run_batch_inference(
        source_dir=args.source,
        output_dir=args.output,
        max_samples=args.samples,
        random_sample=args.random,
        bdd_only=args.bdd_only,
        **options,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, cv2.error, FloatingPointError) as error:
        sys.exit(f"Inference failed: {error}")
