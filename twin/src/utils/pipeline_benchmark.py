"""Time three independent passes through the production video pipeline."""
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

from ..infer import ADASInferencePipeline, process_stream
from .benchmark_metrics import MemoryTrace, percentiles, stage_percentiles, print_summary
from .benchmarking import checkpoint_identity, environment
from .evaluation import fp32_evaluation
from .inference_io import staged_output, verify_video

# Nested methods contribute only their exclusive time to each group.
GROUPS = {
    "boundaries": ("_boundaries",),
    "lane_target": ("_lane_target", "_single_width", "_consistent_recovery"),
    "corridor": ("_corridor", "_conflicting_region"),
    "fallback": ("_fallback",),
    "temporal": ("_smooth", "_record_width"),
    "offset": ("_estimate_lane_offset", "_set_offset"),
}


class Profile:
    def __init__(self):
        self.rows = []
        self.engine = None
        self.finalize_ms = 0.

    def begin(self):
        self.row = {}
        self.parts = dict.fromkeys(GROUPS, 0.)
        self.last = perf_counter()

    def forward(self, start, duration):
        self.row["preprocess"] = 1000 * (start - self.last)
        self.row["forward"] = 1000 * duration
        self.last = start + duration

    def mark(self, name, start=None):
        end = perf_counter()
        self.row[name] = 1000 * (end - (self.last if start is None else start))
        self.last = end

    def wrap(self, method, group):
        def measured(*args, **kwargs):
            before = sum(self.parts.values())
            start = perf_counter()
            result = method(*args, **kwargs)
            inclusive = 1000 * (perf_counter() - start)
            self.parts[group] += inclusive - (sum(self.parts.values()) - before)
            return result
        return measured

    def detach(self):
        if self.engine is not None:
            for names in GROUPS.values():
                for name in names:
                    delattr(self.engine, name)
            self.engine = None

    def observe(self, engine):
        if self.engine is engine:
            return
        self.detach()
        self.engine = engine
        for group, names in GROUPS.items():
            for name in names:
                setattr(engine, name, self.wrap(getattr(engine, name), group))

    def finish(self, data, decode, frame_seconds):
        self.parts["other"] = self.row["trajectory"] - sum(self.parts.values())
        self.rows.append(dict(frame=len(self.rows), mode=data["mode"], decode=1000 * decode,
                              direction=data["direction"], offset_normalized=data["offset_normalized"],
                              frame_total=1000 * frame_seconds, trajectory_detail=self.parts, **self.row))


def means(rows):
    return {k: fmean(row[k] for row in rows) for k in rows[0] if k not in
            ("mode", "direction", "offset_normalized", "frame", "trajectory_detail", "frame_total")}


def latency_summary(rows):
    details = [r["trajectory_detail"] for r in rows]
    stages = means(rows)
    return dict(mean_ms=stages, percentiles_ms=stage_percentiles(rows, stages),
                frame_latency_ms=percentiles([r["frame_total"] for r in rows]),
                trajectory_detail_ms=means(details),
                trajectory_percentiles_ms=stage_percentiles(details, details[0]))


def run_pass(pipeline, source, mode, target=None, *, decode_depth=0, encode_depth=0):
    profile = Profile()
    pipeline.trajectory_engine.reset()
    pipeline.profile = profile
    try:
        with MemoryTrace(pipeline.device) as trace:
            start = perf_counter()
            count, _, modes, size, rate = process_stream(
                source, lambda: pipeline, target, headless=mode == "headless", profile=profile,
                decode_depth=decode_depth, encode_depth=encode_depth)
            wall = perf_counter() - start
    finally:
        profile.detach()
        pipeline.profile = None
    verified_ms = None
    if target is not None:
        start = perf_counter()
        verify_video(target, size, rate, count)
        verified_ms = 1000 * (perf_counter() - start)
    rows = profile.rows
    by_mode = {}
    for name, n in modes.items():
        subset = [r for r in rows if r["mode"] == name]
        by_mode[name] = dict(count=n, **latency_summary(subset))
    return dict(frame_count=count, size=list(size), source_fps=rate, wall_ms=1000 * wall,
                decode_depth=decode_depth, encode_depth=encode_depth,
                fps=count / wall, by_mode=by_mode, frame_ms=rows, memory=trace.report(),
                over_budget_frames=sum(row["frame_total"] > 1000 / rate for row in rows),
                **latency_summary(rows),
                writer_release_ms=profile.finalize_ms, verification_ms=verified_ms)


def benchmark_pipeline(args, device):
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    job = perf_counter()
    path, meta = checkpoint_identity(args)
    with fp32_evaluation(device):
        env = environment(device)
    amp = getattr(args, "amp", False)
    if amp:
        env["precision"] = "AMP-FP16"
    start = perf_counter()
    pipeline = ADASInferencePipeline(weights_path=path, device=device, arch=args.arch,
                                     temporal=True, ema_alpha=args.smooth, resize_mode=args.resize_mode,
                                     reliable_guidance=args.er_guidance,
                                     warmup=args.warmup, metadata=meta, benchmark_amp=amp)
    startup = 1000 * (perf_counter() - start)
    meta.update(arch=pipeline.arch, parameters=sum(p.numel() for p in pipeline.model.parameters()))
    print(f"Power {env['power']} | SHA-256 {meta['sha256']}", flush=True)
    print(f"Queue depth: decode {args.decode_depth}, encode {args.encode_depth} (0 = inline)", flush=True)
    passes = {}
    with TemporaryDirectory() as folder:
        for mode in ("headless", "hud", "video"):
            if mode == "video":
                target = Path(folder) / "benchmark.mp4"
                with staged_output(target) as staged:
                    result = run_pass(pipeline, args.video, mode, staged, decode_depth=args.decode_depth,
                                      encode_depth=args.encode_depth)
                result.update(codec="mp4v", bytes_written=target.stat().st_size)
            else:
                result = run_pass(pipeline, args.video, mode, decode_depth=args.decode_depth)
            if passes:
                reference = passes["headless"]
                if (any(reference[k] != result[k] for k in ("frame_count", "size", "source_fps"))
                        or any(a["mode"] != b["mode"] for a, b in zip(reference["frame_ms"], result["frame_ms"]))):
                    raise ValueError(f"Stream or guidance modes changed during {mode} pass")
            passes[mode] = result
            print(f"{mode} | {result['frame_count']} frames | {result['fps']:.2f} FPS | mean ms/frame", flush=True)
            print(" | ".join(f"{k} {v:.3f}" for k, v in result["mean_ms"].items()), flush=True)
            print_summary(mode, result["frame_latency_ms"], result["memory"])
            if mode == "video":
                slowest = max(result["frame_ms"], key=lambda row: row["write"])
                print(f"Write P95 {result['percentiles_ms']['write']['p95']:.2f} ms | "
                      f"max {slowest['write']:.2f} ms at frame {slowest['frame']} | "
                      f"release {result['writer_release_ms']:.2f} ms | "
                      f"{result['over_budget_frames']} frames over budget")
    return dict(checkpoint=meta, environment=env, source=str(args.video.resolve()), passes=passes,
                er_guidance=pipeline.trajectory_engine.reliable_guidance,
                startup_ms=startup, warmup_frames=args.warmup, three_pass_job_ms=1000 * (perf_counter()-job),
                resize_mode=args.resize_mode, smooth=args.smooth, use_ego=pipeline.use_ego,
                camera_geometry=asdict(pipeline.trajectory_engine.camera_geometry),
                thresholds={k: getattr(pipeline, k+"_thresh") for k in ("road", "lane", "ego")})
