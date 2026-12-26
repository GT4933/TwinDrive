"""Check interpolation, host counters, allocator peaks and sampler lifetime."""
import sys
from threading import Event
import unittest
from unittest.mock import patch

import torch

from twin.src.utils import benchmark_metrics as metrics


class MetricsTests(unittest.TestCase):
    def test_linear_percentiles(self):
        self.assertEqual(metrics.percentiles([3]), dict(median=3, p95=3, p99=3))
        self.assertEqual(metrics.percentiles([100, 0]), dict(median=50, p95=95, p99=99))
        rows = [{"a": x, "b": 100 - x} for x in range(101)]
        self.assertEqual(metrics.stage_percentiles(rows, ["a"])["a"], dict(median=50, p95=95, p99=99))

    def test_host(self):
        if sys.platform == "win32" or sys.platform.startswith("linux"):
            sample = metrics.host_memory()
            self.assertGreater(sample["process_rss"], 0)
            self.assertGreater(sample["system_available"], 0)
            self.assertEqual(sample["system_used"]+sample["system_available"], sample["system_total"])

    def test_background_sampling_and_cleanup(self):
        sampled = Event()
        calls = []

        def host():
            calls.append(1)
            if len(calls) > 1:
                sampled.set()
            return {"process_rss": len(calls)}

        with patch.object(metrics, "host_memory", side_effect=host):
            with metrics.MemoryTrace(torch.device("cpu"), interval=.01) as trace:
                self.assertTrue(sampled.wait(3))
        self.assertFalse(trace.thread.is_alive())
        result = trace.report()
        self.assertGreaterEqual(len(result["samples"]), 3)
        self.assertEqual(result["allocator_peak_bytes"], {})
        self.assertEqual(result["summary_bytes"]["process_rss"]["delta"], len(calls)-1)
        stamps = [r["elapsed_ms"] for r in result["samples"]]
        self.assertEqual(stamps, sorted(stamps))

    def test_cleanup_after_failure(self):
        with self.assertRaisesRegex(ValueError, "bad input"):
            with metrics.MemoryTrace(torch.device("cpu")) as trace:
                raise ValueError("bad input")
        self.assertFalse(trace.thread.is_alive())

    def test_cuda_stats_have_distinct_scopes(self):
        device = torch.device("cuda:1")
        with patch.object(metrics, "host_memory", return_value={}), patch.object(metrics.torch, "cuda") as cuda:
            cuda.mem_get_info.return_value = (600, 1000)
            cuda.memory_allocated.return_value = 12
            cuda.memory_reserved.return_value = 50
            cuda.max_memory_allocated.return_value = 40
            cuda.max_memory_reserved.return_value = 70
            with metrics.MemoryTrace(device) as trace:
                pass
            cuda.reset_peak_memory_stats.assert_called_once_with(device)
            cuda.synchronize.assert_not_called()
            report = trace.report()
            self.assertEqual(report["summary_bytes"]["device_used"]["max"], 400)
            self.assertEqual(report["summary_bytes"]["allocated"]["max"], 12)
            self.assertEqual(report["allocator_peak_bytes"], {"allocated": 40, "reserved": 70})

