"""Compare matched 8-frame blocks in all six execution orders."""
from itertools import islice, permutations
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from twin.tests.o23_validation import (CLIP, ORDER, SHA, checkpoint_identity, frames, infer,
                                       inference_threads, reference_input)
from twin.src.benchmark_er import on_ac


class Previous(infer.ADASInferencePipeline):
    """Pre-O2/O3 v2lf reference for unpadded 16:9 inputs."""
    @torch.inference_mode()
    def predict(self, frame):
        g, x = reference_input(frame, self.resize_mode, self.original, include_geometry=True)
        if g.content_size != (640, 360):
            raise ValueError("Expected unpadded input")
        x = x.to(self.device)
        with infer.fp32_evaluation(self.device):
            self._sync()
            start = perf_counter()
            outputs = self.model(x)
            self._sync()
            fps = 1 / (perf_counter() - start)
            infer.check_logits(outputs, "inference frame")
        probs = [torch.sigmoid(x)[0,0].float().cpu().numpy() for x in outputs]
        masks = [(p > .5).astype(np.uint8) for p in probs]
        return infer.SegmentationPrediction(*probs, *masks, masks[0] & masks[2], fps, g)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for tag in ORDER:
        model, policy = tag.split("_")
        ref = json.loads(Path(f"outputs/v_er/{tag}.json").read_text())[CLIP.name]["frames"]
        weights = None if model == "A" else Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")
        path, _ = checkpoint_identity(SimpleNamespace(arch="auto", weights=weights, expected_sha256=SHA[model]))
        options = dict(weights_path=path, device="cuda", temporal=True, ema_alpha=.4, reliable_guidance=policy=="er")
        pipes = {key: cls(**options) for key, cls in (("old", Previous), ("one", infer.ADASInferencePipeline),
                                                     ("four", infer.ADASInferencePipeline))}
        pipes["old"].original = infer.validation_transform()
        source = frames()
        results = []
        for block, order in enumerate(permutations(pipes)):
            batch = list(islice(source, 8))
            if not on_ac() or len(batch) != 8:
                raise RuntimeError("AC power and eight frames required")
            for key in order:
                data = []
                with inference_threads(4 if key=="four" else 1, "cuda"):
                    for frame in batch:
                        start = perf_counter()
                        _, output, _ = pipes[key].process_image(frame)
                        data.append(((perf_counter()-start)*1000, output))
                for i, (ms, out) in enumerate(data, block*8):
                    r = ref[i]["production"]
                    if (out["mode"],out["direction"],out["offset_normalized"]) != (r["mode"],r["direction"],r["offset"]):
                        raise ValueError(tag, key, i)
                    results.append(dict(frame=i, variant=key, ms=ms))
        source.close()
        (folder/f"{tag}.json").write_text(json.dumps(results))
        print(tag, {k:48000/sum(r["ms"] for r in results if r["variant"]==k) for k in pipes}, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
