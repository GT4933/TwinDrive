"""
TwinDrive Automated End-to-End ADAS Pipeline Orchestrator.

Automates the complete workflow from environment diagnostics to data preparation,
model training, hardware benchmarking, metric evaluation, and HUD telemetry inference.
Supports TwinDrive (v1, v2, v2lf) and the original base_paper TwinLiteNet model.

Usage Examples:
    # 1. Demo run with environment checks, hardware benchmarks and sample HUD frames
    python run_pipeline.py --mode demo

    # 2. Evaluation run: benchmark hardware, score validation split, generate HUD predictions
    python run_pipeline.py --mode eval

    # 3. Model training: verify data, extract ego masks, train v2lf model, evaluate and test
    python run_pipeline.py --mode train --arch v2lf --epochs 10

    # 4. Base Paper Baseline: evaluate or run inference using the original TwinLiteNet model
    python run_pipeline.py --arch base --weights base_paper/test_/model_2.pth --mode demo
"""

import os
import sys
import time
import argparse
import re
import subprocess

# Prevent thread contention on Windows
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")


from twin.src.utils.split_data import ROOT, YOLOP
from twin.src.utils.checkpoints import resolve_weights
from twin.src.utils.inference_options import add_inference_arguments, positive_samples
from twin.src.utils.video_io import add_video_options
from twin.src.utils.semantic_supervision import add_semantic_arguments
from twin.src.utils.training_options import add_schedule, validate_schedule
from twin.src.utils.lane_versions import LEGACY, add_lane_version
from twin.src.utils.pseudo_supervision import add_pseudo_arguments, resolve_pseudo_arguments, pseudo_suffix


def print_banner(text, fill="="):
    width = 70
    print(f"\n{fill * width}")
    print(f"  {text}")
    print(f"{fill * width}")


def run_command(step_name, command, cwd=None):
    """Executes a pipeline subprocess command with timing and status monitoring."""
    print_banner(f"PIPELINE STEP: {step_name.upper()}")
    display = command if isinstance(command, str) else subprocess.list2cmdline(command)
    print(f"Command : {display}")
    print(f"Working : {cwd or os.getcwd()}")
    start_time = time.time()

    process = subprocess.run(command, shell=isinstance(command, str), cwd=cwd)

    elapsed = time.time() - start_time
    if process.returncode != 0:
        print_banner(f"[FAILED] Step '{step_name}' exited with error code {process.returncode} ({elapsed:.1f}s)", fill="!")
        sys.exit(process.returncode)
    else:
        print(f"\n[OK] Step '{step_name}' completed in {elapsed:.1f}s.")
    return elapsed


def check_pseudo_lanes():
    # train.py validates exact IDD training membership and every mask before use.
    return (ROOT / "train" / YOLOP).is_dir()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="TwinDrive Automated End-to-End Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "eval", "train", "full"],
        default="demo",
        help="demo: quick verification & sample HUD; eval: benchmark & score val set; "
             "train: train model, evaluate & infer; full: also generate missing YOLOP labels if enabled"
    )
    parser.add_argument(
        "--arch",
        choices=["v1", "v2", "v2lf", "base"],
        default="v2lf",
        help="Model architecture: v1, v2, v2lf, or base (original paper) (default: v2lf)"
    )
    add_schedule(parser, default_epochs=10)
    parser.add_argument("--run-name", help="Optional unique suffix for a new TwinDrive training directory")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for training and evaluation (default: 8)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader workers (default: 4, safe for Windows)"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Inference/evaluation checkpoint (v2lf defaults to g3 Experiment A, v2 requires --weights)"
    )
    parser.add_argument(
        "--samples",
        type=positive_samples,
        default=15,
        help="Number of sample predictions to generate in inference (default: 15)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional path to a video file (.mp4) for video stream inference"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="twin/outputs/predictions",
        help="Destination directory for HUD prediction frames"
    )
    parser.add_argument(
        "--force-prep",
        action="store_true",
        help="Force re-running data ingestion and normalization"
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip metric evaluation step"
    )
    add_inference_arguments(parser)
    add_video_options(parser)
    add_lane_version(parser, evaluation=True)
    add_semantic_arguments(parser)
    add_pseudo_arguments(parser, pipeline=True)
    args = parser.parse_args(argv)
    if not args.video and (args.decode_depth or args.encode_depth):
        parser.error("Video queues require --video")
    validate_schedule(parser, args)
    if args.lane_version == "both" and (args.mode != "eval" or args.skip_eval):
        parser.error("--lane-version both requires --mode eval with evaluation enabled")
    if args.lane_version != LEGACY and (args.mode == "demo" or
            (args.mode == "eval" and args.skip_eval) or (args.mode in ("train", "full") and args.arch == "base")):
        parser.error("This mode cannot use the requested lane version")
    if args.eval_json is not None and (args.mode == "demo" or args.skip_eval):
        parser.error("--eval-json requires evaluation")
    if args.run_name is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("--run-name accepts letters, digits, underscores and hyphens")
    if (args.max_updates or args.run_name) and (args.arch == "base" or args.mode not in ("train", "full")):
        parser.error("Update budgets and named runs require TwinDrive train or full mode")
    resolve_pseudo_arguments(parser, args)
    if args.pseudo_lanes and (args.arch == "base" or args.mode not in ("train", "full")):
        parser.error("YOLOP supervision requires TwinDrive train or full mode")
    return args


def main():
    args = parse_args()
    py = f'"{sys.executable}"'
    pipeline_start = time.time()

    # Training modes select their own output checkpoint after the trainer returns.
    if args.mode in ("demo", "eval"):
        args.weights = str(resolve_weights(args.arch, args.weights))

    print_banner(f"STARTING TWINDRIVE PIPELINE [MODE: {args.mode.upper()}]")
    print(f"Target Architecture : {args.arch}")
    if args.mode in ("demo", "eval"):
        print(f"Using Weights       : {args.weights}")
    print(f"Python Environment  : {sys.executable}")

    # -------------------------------------------------------------
    # Step 0: Environment Diagnostics & Directory Scaffolding
    # -------------------------------------------------------------
    run_command("0. Environment Diagnostics", f"{py} setup.py")

    # -------------------------------------------------------------
    # Build images and all three masks together. Never merge with an older split.
    if args.arch != "base" and (args.mode in ("train", "full", "eval") or args.force_prep):
        if not (ROOT / "manifest.json").is_file() or args.force_prep:
            cmd = f"{py} twin/src/utils/prepare_data.py"
            if check_pseudo_lanes():
                cmd += f' --reuse-yolop-from "{ROOT}/train"'
            run_command("1. Prepare and verify dataset", cmd)
        # train.py always runs the same verification before training.
        if args.mode == "eval":
            run_command("2. Verify dataset", f"{py} twin/src/utils/check_processed.py")

    # -------------------------------------------------------------
    # Step 3: Weak Pseudo-Label Generation (Full mode only)
    # -------------------------------------------------------------
    if args.pseudo_lanes and args.mode == "full":
        if not check_pseudo_lanes():
            run_command("3. YOLOP + Paint Pseudo-Labeling", f"{py} twin/src/utils/make_yolop_lanes.py")
        else:
            print("\n[INFO] Pseudo labels found in masks_lanes_pseudo_yolop/. Skipping Step 3.")

    # -------------------------------------------------------------
    # Step 4: Model Training
    # -------------------------------------------------------------
    if args.mode in ("train", "full"):
        if args.arch == "base":
            train_cmd = f"{py} train.py --max_epochs {args.epochs} --batch_size {args.batch_size} --savedir test_"
            run_command("4. Base Paper Model Training", train_cmd, cwd="base_paper")
            args.weights = os.path.join("base_paper", "test_", f"model_{args.epochs - 1}.pth")
        else:
            out_weights_dir = f"twin/weights_{args.arch}_run"
            if args.semantic_weight == 0:
                out_weights_dir += "_baseline"
            out_weights_dir += pseudo_suffix(args)
            if args.lane_version != LEGACY:
                out_weights_dir += "_" + args.lane_version
            if args.run_name:
                out_weights_dir += "_" + args.run_name
            train_cmd = [
                f"{py} twin/src/train.py",
                f"--arch {args.arch}",
                f"--seed {args.seed}",
                f"--batch-size {args.batch_size}",
                f"--workers {args.workers}",
                f"--semantic-weight {args.semantic_weight}",
                f"--lane-version {args.lane_version}",
                "--geometric-aug",
                "--lane-loss tversky",
                "--tversky-alpha 0.9",
                "--tversky-beta 0.1",
                "--lane-overlap-weight 1.0",
                "--lane-focal-gamma 2",
                f"--out-dir {out_weights_dir}"
            ]
            if args.max_updates:
                train_cmd.append(f"--max-updates {args.max_updates} --val-every-updates {args.val_every_updates}")
            else:
                train_cmd.append(f"--epochs {args.epochs}")
            if args.pseudo_lanes:
                train_cmd.append(f"--yolop --pseudo-weight {args.pseudo_weight}")

            run_command("4. Multi-Task Model Training", " ".join(train_cmd))
            args.weights = os.path.join(out_weights_dir, "best_model.pth")

    # -------------------------------------------------------------
    # Step 5: Hardware Profiling & Evaluation
    # -------------------------------------------------------------
    if args.mode in ("demo", "eval", "train", "full"):
        benchmark_cmd = [sys.executable, "twin/src/benchmark.py", "--arch", args.arch,
                         "--weights", args.weights, "--resize-mode", args.resize_mode]
        if args.cpu_threads is not None:
            benchmark_cmd.extend(["--cpu-threads", str(args.cpu_threads)])
        if args.video is not None:
            benchmark_cmd.extend(["--video", args.video])
        run_command("5a. Checkpoint preprocessing and FP32 forward benchmark", benchmark_cmd)

        if args.mode in ("eval", "train", "full") and not args.skip_eval:
            eval_cmd = [sys.executable, "twin/src/evaluate.py", "--arch", args.arch, "--weights", args.weights,
                        "--workers", str(args.workers), "--batch-size", str(args.batch_size),
                        "--lane-version", args.lane_version]
            if args.eval_json is not None:
                eval_cmd.extend(["--eval-json", str(args.eval_json)])
            run_command("5b. Full Metric Evaluation", eval_cmd)

    # Step 6: Keep paths intact, including explicit checkpoint names containing spaces.
    infer_cmd = [sys.executable, "twin/src/infer.py", "--arch", args.arch, "--weights", args.weights,
                 "--road-thresh", str(args.road_thresh), "--lane-thresh", str(args.lane_thresh),
                 "--ego-thresh", str(args.ego_thresh), "--resize-mode", args.resize_mode]
    if args.cpu_threads is not None:
        infer_cmd.extend(["--cpu-threads", str(args.cpu_threads)])
    if args.video is not None:
        video_out = os.path.join(args.output_dir, "annotated_hud_video.mp4")
        infer_cmd.extend(["--video", args.video, "--output", video_out, "--smooth", str(args.smooth)])
        infer_cmd.extend(["--decode-depth", str(args.decode_depth), "--encode-depth", str(args.encode_depth)])
        step = "6. Video ADAS HUD Inference"
    else:
        infer_cmd.extend(["--samples", str(args.samples), "--random", "--output", args.output_dir])
        step = "6. Batch Image ADAS HUD Inference"
    if args.camera_geometry is not None:
        infer_cmd.extend(["--camera-geometry", args.camera_geometry])
    if args.use_ego is not None:
        infer_cmd.append("--use-ego" if args.use_ego else "--no-ego")
    run_command(step, infer_cmd)

    # -------------------------------------------------------------
    # Complete
    # -------------------------------------------------------------
    total_time = time.time() - pipeline_start
    print_banner(f"PIPELINE COMPLETE [SUCCESS] (Total Duration: {total_time:.1f}s)")
    print(f"Processed outputs saved to: '{args.output_dir}'")


if __name__ == "__main__":
    main()
