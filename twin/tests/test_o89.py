import unittest
from unittest.mock import patch

import torch

from twin.src import benchmark
from src.utils.inference_precision import AmpForward
from src.utils.evaluation import check_logits


class PrecisionTests(unittest.TestCase):
    def test_opt_in(self):
        self.assertFalse(benchmark.parse_args([]).amp)
        self.assertTrue(benchmark.parse_args(["--amp", "--device", "cuda"]).amp)
        for flags in (["--mode", "architecture"], ["--device", "cpu"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                benchmark.parse_args(["--amp", *flags])

    def test_cpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            AmpForward(torch.nn.Identity())(torch.zeros(1))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_autocast_scope(self):
        layer = torch.nn.Conv2d(3, 1, 1).cuda().eval()
        x = torch.ones(1, 3, 4, 4, device="cuda")
        seen = []

        def forward(tensor):
            result = layer(tensor)
            seen.append(result.dtype)
            return result, result, result

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            model = AmpForward(forward)
            outputs = model(x)
            self.assertEqual(seen, [torch.float16])
            self.assertEqual(len(outputs), 3)
            check_logits(outputs, "AMP test")
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertEqual(layer.weight.dtype, torch.float32)
            layer.weight.fill_(float("inf"))
            with self.assertRaises(FloatingPointError):
                check_logits(model(x), "AMP test")

