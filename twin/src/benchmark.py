"""Benchmark trained weights on real inputs or compare synthetic architecture costs."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in [ROOT, os.path.join(ROOT, "twin"), os.path.join(ROOT, "base_paper")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import torch
from src.utils.benchmark_metrics import print_summary
from src.utils.benchmarking import DEFAULT_IMAGES, benchmark, sustained
from src.utils.evaluation import fp32_evaluation
from src.utils.inference_options import add_threads, inference_threads
from src.utils.video_io import add_video_options
from src.utils.inference_options import DEFAULT_RESIZE, RESIZE_MODES, DEFAULT_SMOOTHING, validate_smoothing


def conv_macs(model, x):
    total = 0
    def hook(mod, inputs, output):
        nonlocal total
        if isinstance(mod, torch.nn.Conv2d):
            total += output.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, torch.nn.ConvTranspose2d):
            total += inputs[0].numel() * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1] // mod.groups
    handles = [m.register_forward_hook(hook) for m in model.modules()]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()
    return total


def latency_ms(model, x, warmup=20, iters=100, repeats=3):
    """Returns per-repeat mean latency in ms (model only, batch 1)."""
    with torch.inference_mode(), fp32_evaluation(x.device):
        for _ in range(warmup):
            model(x)
    return sustained(model, [x], iters, repeats)

def total_flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops()

def architectures(args, device):
    from src.models.twindrive_v1 import TwinDriveV1
    from src.models.twindrive_v2 import TwinDriveV2, TwinDriveV2LaneFix
    from base_paper.model.TwinLite import TwinLiteNet as BaseTwinLiteNet

    print("Synthetic architecture comparison | untrained | FP32 | batch 1")
    models = {"TwinDrive v1": TwinDriveV1, "TwinDrive v2": TwinDriveV2, "TwinDrive v2lf": TwinDriveV2LaneFix,
              "TwinLiteNet (base)": BaseTwinLiteNet}
    print(f"{'model':20s} {'params':>10s} {'conv GMACs':>11s} {'conv GFLOPs':>12s} {'all GFLOPs':>11s} "
          f"{'block means ms/frame':>26s} {'TFLOPS':>7s}")
    for name, cls in models.items():
        model = cls().eval()
        x_cpu = torch.zeros(1, 3, 360, 640)
        params = sum(p.numel() for p in model.parameters())
        macs = conv_macs(model, x_cpu)
        flops_all = total_flops(model, x_cpu)
        line = f"{name:20s} {params:>10,d} {macs / 1e9:>11.2f} {2 * macs / 1e9:>12.2f} {flops_all / 1e9:>11.2f}"
        model = model.to(device)
        runs = latency_ms(model, torch.randn(1, 3, 360, 640, device=device),
                          args.warmup, args.iterations, args.repeats)
        tflops = flops_all / (sum(runs) / len(runs) / 1e3) / 1e12
        line += "   " + ", ".join(f"{r:.2f}" for r in runs) + f"   {tflops:>6.2f}"
        print(line)
    print(f"Model only | {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive count")
    return int(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amp", action="store_true", help="Experimental CUDA FP16 autocast for real-input benchmarks")
    add_threads(parser)
    add_video_options(parser)
    parser.add_argument("--mode", choices=("checkpoint", "architecture", "pipeline"), default="checkpoint")
    parser.add_argument("--arch", choices=("auto", "base", "v1", "v2", "v2lf"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--expected-sha256", help="Fail before loading if the checkpoint digest differs")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, help="Image or folder (default g3 validation images)")
    inputs.add_argument("--video", type=Path, help="Read consecutive frames from the start")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES)
    parser.add_argument("--smooth", type=validate_smoothing, help="Pipeline video EMA (default 0.4)")
    parser.add_argument("--er-guidance", action="store_true", help="Enable the complete production ER policy in pipeline mode")
    parser.add_argument("--samples", type=positive, help="Maximum real frames (default 64)")
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--iterations", type=positive, help="Resident forwards per repeat")
    parser.add_argument("--repeats", type=positive)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--report", type=Path, help="New JSON report file for checkpoint or pipeline mode")
    args = parser.parse_args(argv)
    if args.amp and (args.mode == "architecture" or args.device == "cpu"):
        parser.error("--amp requires a CUDA checkpoint or pipeline benchmark")
    if args.mode != "pipeline" and (args.decode_depth or args.encode_depth):
        parser.error("Video queues require --mode pipeline")
    if args.er_guidance and args.mode != "pipeline":
        parser.error("--er-guidance requires pipeline mode")
    if args.mode == "architecture" and any(x is not None for x in
            (args.arch, args.weights, args.expected_sha256, args.source, args.video,
             args.samples, args.resize_mode, args.report, args.cpu_threads)):
        parser.error("Architecture mode uses all models and synthetic inputs. Remove checkpoint-only options.")
    if args.mode == "pipeline":
        if not args.video or args.samples or args.iterations or args.repeats:
            parser.error("Pipeline mode requires --video and processes the entire clip without sampling or repeats.")
        if args.smooth is None:
            args.smooth = DEFAULT_SMOOTHING
    elif args.smooth is not None:
        parser.error("--smooth requires pipeline mode")
    args.iterations = args.iterations or 50
    args.repeats = args.repeats or 3
    args.arch = args.arch or "auto"
    args.source = args.source or DEFAULT_IMAGES
    args.resize_mode = args.resize_mode or DEFAULT_RESIZE
    args.samples = args.samples or 64
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if args.mode == "architecture":
        return architectures(args, device)
    with inference_threads(args.cpu_threads, device.type):
        return run_real(args, device)


def run_real(args, device):
    if args.report and args.report.exists():
        raise FileExistsError(f"Report exists: {args.report}")
    if args.mode == "pipeline":
        from src.utils.pipeline_benchmark import benchmark_pipeline
        result = benchmark_pipeline(args, device)
        print(f"Video verification {result['passes']['video']['verification_ms']:.1f} ms | "
              f"three-pass job {result['three_pass_job_ms']/1000:.2f} s")
    else:
        result = benchmark(args, device)
        print(f"Parameters {result['checkpoint']['parameters']:,} | load {result['load_ms']:.1f} ms | "
              f"{args.warmup} warm-up frames {result['warmup_ms']:.1f} ms")
        print(f"{result['frame_count']} real inputs | {args.resize_mode} | mean ms/frame")
        print(" | ".join(f"{stage} {ms:.3f}" for stage, ms in result["mean_ms"].items()))
        print_summary("Forward", result["percentiles_ms"]["forward"], result["memory"])
        print(f"Synchronized forward only {result['forward_fps']:.2f} FPS")
        print(f"Sustained model only {result['sustained']['fps']:.2f} FPS "
              f"({args.repeats} x {args.iterations} resident forwards)")
    if args.report:
        body = json.dumps(result, indent=2, allow_nan=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as out:
            out.write(body + "\n")
        print(f"Report saved to {args.report}")


if __name__ == "__main__":
    try:
        main()
    except (cv2.error, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        sys.exit(f"Benchmark failed: {error}")
