"""Shared batch-one stages for inference and checkpoint timing."""
import cv2
import numpy as np
import torch

from .frame_geometry import FrameGeometry
from .split_data import SIZE


def prepare_rgb(bgr, resize_mode):
    geometry = FrameGeometry.for_frame(bgr, resize_mode)
    # Channel permutation commutes with resize and neutral-gray padding.
    return geometry, cv2.cvtColor(geometry.prepare(bgr), cv2.COLOR_BGR2RGB)


class RGBNormalizer:
    """Compile the fixed validation normalization for every uint8 value once."""
    def __init__(self, transform):
        ramp = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        ramp[0, :256] = np.arange(256, dtype=np.uint8)[:, None]
        self.tables = transform(image=ramp)["image"][:, 0, :256].numpy().copy()

    def nchw(self, rgb):
        # Independent storage per frame. Also usable directly as an ONNX input.
        planes = np.empty((1, 3, *rgb.shape[:2]), dtype=np.float32)
        for channel, lut, dst in zip(cv2.split(rgb), self.tables, planes[0], strict=True):
            cv2.LUT(channel, lut, dst=dst)
        return planes


def prepare_tensor(rgb, transform):
    if isinstance(transform, RGBNormalizer):
        return torch.from_numpy(transform.nchw(rgb))
    return transform(image=rgb)["image"].unsqueeze(0).contiguous()


def transfer(tensor, device):
    return tensor.to(device, dtype=torch.float32)
