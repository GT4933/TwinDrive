"""Windows O1. Run from project/ with the V3 records available."""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch

from twin.src.benchmark import parse_args
from src.utils import pipeline_benchmark as pb

CLIP = Path("outputs/r345/challenge.mp4")
ORDER = ["A_tr", "LR5_er", "LR5_tr", "A_er"]
SHA = {"A": "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6",
       "LR5": "a9cbad155f841563a92884938d8d5b42ece9ce73dc4ff2fd6d5bf057fb168995"}


class Sensors:
    def __init__(self):
        self.lib = c.WinDLL("nvml.dll")
        self.handle = c.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.handle)):
            raise RuntimeError("NVML unavailable")
        self.image = np.random.default_rng(42).integers(256, size=(720, 1280, 3), dtype=np.uint8)
        self.buffer = np.empty_like(self.image)
        self.sample()

    def read(self, name, *args):
        value = c.c_ulonglong()
        rc = getattr(self.lib, "nvmlDeviceGet"+name)(self.handle, *args, c.byref(value))
        if rc:
            raise RuntimeError((name, rc))
        return value.value

    def sample(self):
        status = (c.c_ubyte * 12)()
        if not c.windll.kernel32.GetSystemPowerStatus(c.byref(status)) or status[0] != 1:
            raise RuntimeError("AC power required")
        idle, kernel, user = c.c_ulonglong(), c.c_ulonglong(), c.c_ulonglong()
        if not c.windll.kernel32.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
            raise OSError("CPU counters unavailable")
        freq = (c.c_ulong * (6*os.cpu_count()))()
        rc = c.windll.powrprof.CallNtPowerInformation(11, None, 0, freq, c.sizeof(freq))
        t = time.perf_counter()
        row = dict(t=t, ac=True, charge=status[2], charging=bool(status[1]&8),
                   total=kernel.value+user.value, idle=idle.value, process=time.process_time(),
                   reported_mhz=None if rc else list(freq[2::6]), cores=os.cpu_count(),
                   temp=self.read("Temperature", 0), mhz=self.read("ClockInfo", 0),
                   watts=self.read("PowerUsage")/1000, reasons=self.read("CurrentClocksThrottleReasons"),
                   gpu=self.read("UtilizationRates") & 0xffffffff)
        begin = time.perf_counter()
        for _ in range(3):
            cv2.addWeighted(self.image, .65, self.image, .35, 0, dst=self.buffer)
        row.update(blend_ms=(time.perf_counter()-begin)*1000/3, overhead_ms=(time.perf_counter()-t)*1000)
        return row


def trial(tag, sensors):
    model, policy = tag.split("_")
    flags = ["--mode", "pipeline", "--video", str(CLIP), "--expected-sha256", SHA[model]]
    if model == "LR5":
        flags += ["--weights", "twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth"]
    if policy == "er":
        flags.append("--er-guidance")
    args = parse_args(flags)
    path, meta = pb.checkpoint_identity(args)
    device = torch.device("cuda")
    with pb.fp32_evaluation(device):
        env = pb.environment(device)
    pipe = pb.ADASInferencePipeline(weights_path=path, device=device, arch=args.arch, temporal=True,
                                    ema_alpha=args.smooth, resize_mode=args.resize_mode,
                                    reliable_guidance=args.er_guidance, warmup=args.warmup, metadata=meta)
    if pipe.trajectory_engine.reliable_guidance != (policy == "er"):
        raise ValueError(tag)
    samples = [dict(frame=-1, **sensors.sample())]
    ends = []

    class Timed(pb.Profile):
        def finish(self, *args):
            ends.append(time.perf_counter())
            super().finish(*args)
            if ends[-1] - samples[-1]["t"] >= .5:
                samples.append(dict(frame=len(ends)-1, **sensors.sample()))

    with TemporaryDirectory() as folder, patch.object(pb, "Profile", Timed):
        result = pb.run_pass(pipe, CLIP, "video", Path(folder)/"timing.mp4")
    reference = json.loads(Path(f"outputs/v_er/{tag}.json").read_text())[CLIP.name]["frames"]
    for r, ref in zip(result["frame_ms"], reference, strict=True):
        d = ref["production"]
        if (r["mode"], r["direction"], r["offset_normalized"]) != (d["mode"], d["direction"], d["offset"]):
            raise ValueError((tag, r["frame"]))
    return dict(tag=tag, checkpoint=meta, environment=env, samples=samples, ends=ends, video=result)


def replay(folder):
    """Time adjacent TR/ER calls, swapping first position on each frame and repeat."""
    from twin.src.v3_capture import TrajectoryEngine, decision
    from src.utils.frame_geometry import FrameGeometry

    cv2.setNumThreads(1)
    g = FrameGeometry.for_frame(np.empty((720, 1280, 3), np.uint8), "letterbox")
    folder.mkdir(parents=True, exist_ok=False)
    for model in SHA:
        refs = {policy: json.loads(Path(f"outputs/v_er/{model}_{policy}.json").read_text())[CLIP.name]
                for policy in ("tr", "er")}
        with np.load(f"outputs/tr/inputs/{model}_challenge.npz", allow_pickle=False) as z:
            if z["checkpoint"] != SHA[model] or z["source"] != hashlib.sha256(CLIP.read_bytes()).hexdigest():
                raise ValueError(model)
            masks, values, width = z["masks"], z["values"], int(z["width"])
        if len(masks) != 251 or (width, masks.shape[2]) != g.content_size:
            raise ValueError(model)
        records = []
        for rep in range(2):
            engines = {p: TrajectoryEngine(g.content_size, .4, temporal=True, reliable_guidance=p=="er")
                       for p in refs}
            index = 0
            for frame, bits in enumerate(masks):
                road, lane, ego = np.unpackbits(bits, axis=-1, count=width)
                end = index + int(lane.sum())
                prob = np.zeros_like(lane, dtype=np.float32)
                prob[lane > 0] = values[index:end]
                index = end
                times = dict(rep=rep, frame=frame)
                for policy in (list(refs) if (frame+rep)%2 else list(reversed(refs))):
                    start = time.perf_counter()
                    result = engines[policy].process_frame(road, lane, ego, prob)
                    times[policy] = (time.perf_counter()-start)*1000
                    got = decision(g.source_trajectory(result), g, road, ego)
                    ref = refs[policy]["frames"][frame]["production"]
                    if any(got[k] != ref[k] for k in ("mode", "direction", "offset")):
                        raise ValueError((model, frame, policy))
                records.append(times)
            if index != len(values):
                raise ValueError(model)
        (folder/f"{model}.json").write_text(json.dumps(records, allow_nan=False))


def main(folder, thread_control=False, paired=False):
    if paired:
        return replay(folder)
    if hashlib.sha256(CLIP.read_bytes()).hexdigest() != "e91ddd5dcae65c2570bb2ee72d9b268c296f6893bf3eb68e7976b843e0e53a47":
        raise ValueError(CLIP)
    folder.mkdir(parents=True, exist_ok=False)
    sensors = Sensors()
    if thread_control:
        # Repeat A TR at the original thread count around the intervention.
        # No persistent environment, power plan or production setting changes.
        original = torch.get_num_threads()
        try:
            for label, threads, order in (("before", original, ["A_tr"]),
                                          ("1", 1, ORDER), ("2", 1, ORDER[::-1]),
                                          ("after", original, ["A_tr"])):
                torch.set_num_threads(threads)
                for tag in order:
                    out = trial(tag, sensors)
                    (folder/f"{label}_{tag}.json").write_text(json.dumps(out, allow_nan=False))
                    print(label, threads, tag, out["video"]["fps"], flush=True)
                    del out
        finally:
            torch.set_num_threads(original)
        return
    for run, order in enumerate((ORDER, ORDER[::-1]), 1):
        baseline = []
        for _ in range(30):
            baseline.append(sensors.sample())
            time.sleep(1)
        (folder/f"idle{run}.json").write_text(json.dumps(baseline))
        for tag in order:
            out = trial(tag, sensors)
            (folder/f"{run}_{tag}.json").write_text(json.dumps(out, allow_nan=False))
            print(run, tag, out["video"]["fps"], out["video"]["frame_latency_ms"], flush=True)
            del out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--thread-control", action="store_true")
    mode.add_argument("--paired", action="store_true")
    main(**vars(parser.parse_args()))
