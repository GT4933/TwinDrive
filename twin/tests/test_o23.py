"""O2/O3 exact CPU input, segmentation and CLI contracts."""
import unittest

import cv2
import numpy as np
import torch

from twin.src import infer
from src.utils.inference_input import RGBNormalizer, prepare_rgb, prepare_tensor
from src.utils.inference_options import inference_threads


class OptimizedInput(unittest.TestCase):
    def test_rgb_contract(self):
        rng = np.random.default_rng(42)
        for base in (False, True):
            transform = infer.validation_transform(base=base)
            normalizer = RGBNormalizer(transform)
            for mode in ("letterbox", "stretch"):
                for h, w in ((360,640), (720,1280), (721,1279), (511,287), (37,1), (1,701)):
                    frame = rng.integers(256, size=(h,w,3), dtype=np.uint8)
                    g, rgb = prepare_rgb(frame, mode)
                    original = g.prepare(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    np.testing.assert_array_equal(rgb, original)
                    tensor = prepare_tensor(rgb, normalizer)
                    self.assertEqual(tensor.shape, (1,3,360,640))
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(tensor.is_contiguous())
                    self.assertTrue(torch.equal(tensor, prepare_tensor(original, transform)))

    def test_thread_scope(self):
        old = torch.get_num_threads()
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with inference_threads(None, "cuda"):
                self.assertEqual(torch.get_num_threads(), 1)
                with inference_threads(2, "cpu"):
                    self.assertEqual(torch.get_num_threads(), 2)
                raise RuntimeError("deliberate")
        self.assertEqual(torch.get_num_threads(), old)

    def test_packed_logits(self):
        probs = infer.ADASInferencePipeline._probabilities
        for count in (2,3):
            x = [torch.randn(1,1,360,640) for _ in range(count)]
            for actual, raw in zip(probs(x), x, strict=True):
                np.testing.assert_array_equal(actual, raw.sigmoid()[0,0].numpy())
            x[-1][0,0,1,1] = float("inf")
            with self.assertRaises(FloatingPointError):
                probs(x)
            with self.assertRaises(ValueError):
                probs([x[0].double(), x[-1]])
