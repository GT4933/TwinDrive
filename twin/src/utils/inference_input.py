"""Shared batch-one stages for inference and checkpoint timing."""
import cv2
import torch

from .frame_geometry import FrameGeometry


def prepare_rgb(bgr, resize_mode):
    geometry = FrameGeometry.for_frame(bgr, resize_mode)
    return geometry, geometry.prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def prepare_tensor(rgb, transform):
    return transform(image=rgb)["image"].unsqueeze(0).contiguous()


def transfer(tensor, device):
    return tensor.to(device, dtype=torch.float32)
