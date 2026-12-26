"""Frame latency distributions and per-phase memory traces for real benchmarks."""
import ctypes
from pathlib import Path
from statistics import fmean
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch


def percentiles(values):
    median, p95, p99 = np.percentile(values, [50, 95, 99], method="linear")
    return dict(median=float(median), p95=float(p95), p99=float(p99))


def stage_percentiles(rows, keys):
    return {key: percentiles([r[key] for r in rows]) for key in keys}


def print_summary(label, latency, memory):
    print(f"{label} ms | median {latency['median']:.3f} | P95 {latency['p95']:.3f} | P99 {latency['p99']:.3f}")
    peaks = {k: v["max"] for k, v in memory["summary_bytes"].items()
             if k in ("process_rss", "system_used", "device_used")}
    peaks.update(memory["allocator_peak_bytes"])
    print(f"Memory MiB | {len(memory['samples'])} samples | " +
          " | ".join(f"peak {k} {v / 2**20:.1f}" for k, v in peaks.items()), flush=True)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("remaining", ctypes.c_uint64 * 5)]


class ProcessCounters(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                ("peak_rss", ctypes.c_size_t), ("rss", ctypes.c_size_t),
                ("remaining", ctypes.c_size_t * 6)]


def host_memory():
    if sys.platform == "win32":
        system, process = MemoryStatus(), ProcessCounters()
        system.length = ctypes.sizeof(system)
        process.length = ctypes.sizeof(process)
        kernel = ctypes.windll.kernel32
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(system)):
            raise ctypes.WinError()
        # GetCurrentProcess returns the pseudo-handle (HANDLE)-1.
        if not kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(process), process.length):
            raise ctypes.WinError()
        total, available, rss = system.total, system.available, process.rss
    elif sys.platform.startswith("linux"):
        def kib(path):
            return {line.split(":")[0]: int(line.split()[1]) * 1024
                    for line in Path(path).read_text().splitlines() if line.endswith(" kB")}
        info = kib("/proc/meminfo")
        total, available, rss = info["MemTotal"], info["MemAvailable"], kib("/proc/self/status")["VmRSS"]
    else:
        return {}
    return dict(process_rss=rss, system_total=total, system_available=available, system_used=total-available)


class MemoryTrace:
    """Start/end snapshots plus periodic samples. No CUDA synchronization in the sampler."""
    def __init__(self, device, interval=.5):
        self.device = device
        self.interval = interval
        self.stop = Event()
        self.samples = []
        self.error = None
        self.peaks = {}

    def sample(self):
        values = host_memory()
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            values.update(device_used=total-free, device_total=total,
                          allocated=torch.cuda.memory_allocated(self.device),
                          reserved=torch.cuda.memory_reserved(self.device))
        self.samples.append(dict(elapsed_ms=1000*(perf_counter()-self.start), bytes=values))

    def collect(self):
        try:
            while not self.stop.wait(self.interval):
                self.sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = perf_counter()
        self.sample()
        self.thread = Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        if exc_type is not None:
            return
        if self.error is not None:
            raise RuntimeError("Memory sampling failed") from self.error
        self.sample()
        if self.device.type == "cuda":
            self.peaks = dict(allocated=torch.cuda.max_memory_allocated(self.device),
                              reserved=torch.cuda.max_memory_reserved(self.device))

    def report(self):
        summary = {}
        for key in self.samples[0]["bytes"]:
            values = [row["bytes"][key] for row in self.samples]
            summary[key] = dict(start=values[0], end=values[-1], min=min(values), max=max(values),
                                mean=fmean(values), delta=values[-1]-values[0])
        return dict(interval_ms=1000*self.interval, samples=self.samples, summary_bytes=summary,
                    allocator_peak_bytes=self.peaks, host_available="process_rss" in summary)

