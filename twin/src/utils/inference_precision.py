"""Experimental CUDA forward policy for benchmarks only."""
import torch


class AmpForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tensor):
        if tensor.device.type != "cuda":
            raise ValueError("FP16 autocast requires CUDA")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = self.model(tensor)
        # Keep non-finite checks, probabilities and decisions in FP32.
        return tuple(x.float() for x in outputs)
