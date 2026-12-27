"""Opt-in O2/O3 CUDA parity and paired stage timings on the local checkpoints."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from twin.src.o1_latency import CLIP, ORDER, SHA
from src import infer
from src.utils.pipeline_benchmark import checkpoint_identity
from src.utils.benchmarking import DEFAULT_IMAGES, image_paths
from src.utils.inference_input import prepare_rgb, prepare_tensor
from src.utils.inference_options import inference_threads


def reference_input(frame, mode, transform, include_geometry=False):
    geometry = infer.FrameGeometry.for_frame(frame, mode)
    rgb = geometry.prepare(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    tensor = transform(image=rgb)["image"].unsqueeze(0).contiguous()
    return (geometry, tensor) if include_geometry else tensor


def reference_probs(outputs):
    infer.check_logits(outputs, "original")
    return [x.sigmoid()[0, 0].cpu().numpy() for x in outputs]


def compare(fns, index):
    result, elapsed = {}, {}
    for name in (list(fns) if index % 2 else reversed(fns)):
        start = perf_counter_ns()
        result[name] = fns[name]()
        elapsed[name] = (perf_counter_ns() - start) / 1e6
    return result["old"], result["new"], elapsed


def frames():
    cap = cv2.VideoCapture(str(CLIP))
    try:
        for i in range(64):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(i)
            yield frame
    finally:
        cap.release()
    for path in image_paths(DEFAULT_IMAGES, 32):
        yield cv2.imread(str(path))
    for size in ((801, 603), (361, 641), (1081, 361), (127, 83)):
        yield cv2.resize(frame, size)


@torch.inference_mode()
def validate(tag):
    model, policy = tag.split("_")
    weights = None if model == "A" else Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")
    path, _ = checkpoint_identity(SimpleNamespace(arch="auto", weights=weights, expected_sha256=SHA[model]))
    options = dict(weights_path=path, device="cuda", temporal=True, ema_alpha=.4, reliable_guidance=policy=="er")
    old, new = (infer.ADASInferencePipeline(**options) for _ in range(2))
    original = infer.validation_transform()
    records = []
    for i, frame in enumerate(frames()):
        if i >= 64:
            for pipe in (old, new):
                pipe.trajectory_engine.reset()
        g = infer.FrameGeometry.for_frame(frame, new.resize_mode)
        a, b, before = compare(dict(
            old=lambda: reference_input(frame, new.resize_mode, original),
            new=lambda: prepare_tensor(prepare_rgb(frame, new.resize_mode)[1], new.transform)), i)
        if not torch.equal(a, b):
            raise AssertionError((tag, i, "input"))
        with infer.fp32_evaluation(new.device):
            logits = old.model(a.cuda())
            captured = []
            with new.model.register_forward_hook(lambda _, inputs, out: captured.append((inputs[0], out))):
                pred = new.predict(frame)
            actual, heads = captured[0]
            if not torch.equal(actual.cpu(), a) or not all(torch.equal(x,y) for x,y in zip(logits, heads, strict=True)):
                raise AssertionError((tag, i, "logits"))
            reference, packed, after = compare(dict(old=lambda: reference_probs(logits),
                                                     new=lambda: new._probabilities(logits)), i)
        valid = np.zeros((360, 640), bool)
        g.content(valid)[:] = True
        for prob, combined in zip(reference, packed, strict=True):
            np.testing.assert_array_equal(prob, combined)
            prob[~valid] = 0
        masks = [(prob > .5).astype(np.uint8) for prob in reference]
        expected = infer.SegmentationPrediction(*reference, *masks, masks[0] & masks[2], 25., g)
        fixed = replace(pred, fps=25.)
        for key, value in vars(expected).items():
            np.testing.assert_equal(value, getattr(fixed, key), err_msg=f"{tag} {i} {key}")
        with patch.object(old, "predict", return_value=expected), patch.object(new, "predict", return_value=fixed):
            hud, data, _ = old.process_image(frame)
            rendered, result, _ = new.process_image(frame)
        np.testing.assert_array_equal(hud, rendered)
        np.testing.assert_equal(data, result)
        records.append(dict(frame=i, input_ms=before, probabilities_ms=after))
    return records


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    with inference_threads(1, "cuda"):
        for tag in ORDER:
            records = validate(tag)
            (folder/f"{tag}.json").write_text(json.dumps(records))
            print(tag, len(records), "exact matches", flush=True)
