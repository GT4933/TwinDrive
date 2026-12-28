"""B1–B3. Batch-one stage timings in milliseconds, FP32 by default."""
import hashlib
import platform
import statistics
import sys
import time

import cv2
import torch

from .benchmark_metrics import MemoryTrace, stage_percentiles
from .checkpoints import PROJECT, load_model, resolve_weights
from .dataset import validation_transform
from .evaluation import check_logits, fp32_evaluation
from .inference_precision import AmpForward
from .inference_input import RGBNormalizer, prepare_rgb, prepare_tensor, transfer
from .split_data import ROOT, SIZE

DEFAULT_IMAGES = PROJECT / ROOT / "val/images"
STAGES = ("decode", "rgb_resize", "normalize_tensor", "transfer", "sync_wait", "forward")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def environment(device):
    info = dict(python=platform.python_version(), os=platform.platform(), torch=str(torch.__version__),
                cuda_runtime=torch.version.cuda, opencv=cv2.__version__, device=str(device),
                torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads(),
                power="unknown", precision="FP32", batch_size=1, input_size=list(SIZE))
    if sys.platform == "win32":
        import ctypes
        status = (ctypes.c_ubyte * 12)()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            info["power"] = {0: "battery", 1: "AC"}.get(status[0], "unknown")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(gpu=props.name, vram_bytes=props.total_memory, cudnn=torch.backends.cudnn.version(),
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    conv_precision=torch.backends.cudnn.conv.fp32_precision,
                    matmul_precision=torch.backends.cuda.matmul.fp32_precision)
    return info


def image_paths(source, count):
    if source.is_file():
        return [source]
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not paths:
        raise ValueError(f"No images in {source}")
    n = min(count, len(paths))
    # Spread the deterministic subset across both domains in the sorted g3 split.
    return [paths[round(i * (len(paths)-1) / max(1, n-1))] for i in range(n)]


def frames(source, video, count):
    if video is None:
        for path in image_paths(source, count):
            start = time.perf_counter_ns()
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            ms = elapsed(start)
            if frame is None:
                raise ValueError(f"Cannot decode image {path}")
            yield path.name, frame, ms
        return
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {video}")
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        for i in range(count):
            start = time.perf_counter_ns()
            ok, frame = cap.read()
            ms = elapsed(start)
            if not ok or frame is None:
                if i == 0 or (expected > 0 and i < round(expected)):
                    raise ValueError(f"Cannot decode frame {i} of {video}")
                break
            yield f"{video.name}#{i}", frame, ms
    finally:
        cap.release()


def sustained(model, tensors, iterations, repeats):
    """Device-resident throughput. Synchronize only at the edges of a timed block."""
    device = tensors[0].device
    runs = []
    with torch.inference_mode(), fp32_evaluation(device):
        for _ in range(repeats):
            sync(device)
            start = time.perf_counter_ns()
            for i in range(iterations):
                outputs = model(tensors[i % len(tensors)])
            sync(device)
            runs.append(elapsed(start) / iterations)
            check_logits(outputs, "sustained benchmark")
    return runs


def timed_forward(model, frame, transform, device, resize_mode):
    """Exclude validation, preceding work and probability extraction from forward latency."""
    sync(device)
    start = time.perf_counter_ns()
    geometry, rgb = prepare_rgb(frame, resize_mode)
    prepared = time.perf_counter_ns()
    host = prepare_tensor(rgb, transform)
    ready = time.perf_counter_ns()
    tensor = transfer(host, device)
    copied = time.perf_counter_ns()
    sync(device)
    submitted = time.perf_counter_ns()
    outputs = model(tensor)
    sync(device)
    finished = time.perf_counter_ns()
    check_logits(outputs, "benchmark frame")
    result = dict(size=list(geometry.source_size), rgb_resize=(prepared-start)/1e6,
                  normalize_tensor=(ready-prepared)/1e6, transfer=(copied-ready)/1e6,
                  sync_wait=(submitted-copied)/1e6, forward=(finished-submitted)/1e6)
    return tensor, result


def checkpoint_identity(args):
    path = resolve_weights(args.arch, args.weights)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.expected_sha256 and fingerprint != args.expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path}")
    return path, dict(path=str(path.resolve()), sha256=fingerprint)


@torch.inference_mode()
def benchmark(args, device):
    path, meta = checkpoint_identity(args)
    fingerprint = meta["sha256"]
    start = time.perf_counter_ns()
    model, arch = load_model(args.arch, path, device, metadata=meta)
    sync(device)
    load_ms = elapsed(start)
    meta.update(arch=arch, parameters=sum(p.numel() for p in model.parameters()))
    transform = RGBNormalizer(validation_transform(base=arch == "base"))
    rows, resident = [], []
    with fp32_evaluation(device):
        env = environment(device)
        if getattr(args, "amp", False):
            model = AmpForward(model).eval()
            env["precision"] = "AMP-FP16"
        print(f"Device {device} | power {env['power']} | {env['precision']} | batch 1 | SHA-256 {fingerprint}", flush=True)
        sample = torch.zeros((1, 3, SIZE[1], SIZE[0]), device=device, dtype=torch.float32)
        sync(device)
        start = time.perf_counter_ns()
        for _ in range(args.warmup):
            outputs = model(sample)
        sync(device)
        warmup_ms = elapsed(start)
        check_logits(outputs, "benchmark warm-up")
        with MemoryTrace(device) as trace:
            for name, frame, decode_ms in frames(args.source, args.video, args.samples):
                tensor, row = timed_forward(model, frame, transform, device, args.resize_mode)
                rows.append(dict(input=name, decode=decode_ms, **row))
                if len(resident) < min(8, args.iterations):
                    resident.append(tensor)
    with MemoryTrace(device) as resident_trace:
        runs = sustained(model, resident, args.iterations, args.repeats)
    means = {stage: statistics.fmean(row[stage] for row in rows) for stage in STAGES}
    return dict(checkpoint=meta, environment=env, resize_mode=args.resize_mode,
                source=str((args.video or args.source).resolve()), source_type="video" if args.video else "image",
                load_ms=load_ms, warmup_ms=warmup_ms, warmup_frames=args.warmup,
                frame_count=len(rows), frame_ms=rows, mean_ms=means, forward_fps=1000/means["forward"],
                percentiles_ms=stage_percentiles(rows, STAGES), memory=trace.report(),
                sustained=dict(memory=resident_trace.report(), resident_inputs=len(resident), iterations_per_repeat=args.iterations,
                               repeat_ms_per_frame=runs, fps=1000/statistics.fmean(runs)))
