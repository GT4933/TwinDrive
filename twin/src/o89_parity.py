"""Fresh paired FP32 and AMP predictions. No training or model mutation."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from twin.src.o89_benchmark import CLIP, CLIP_SHA, LR5, SHA
from twin.src.v3_capture import decision
from src.infer import ADASInferencePipeline, TrajectoryEngine
from src.utils.benchmarking import DEFAULT_IMAGES, checkpoint_identity, image_paths, frames
from src.utils.inference_options import inference_threads


def differences(a, b):
    delta = np.abs(a-b)
    return dict(max=float(delta.max()), total=float(delta.sum(dtype=np.float64)))


def compare(predictions, logits):
    a, b = predictions
    g = a.geometry
    result = dict(pixels=int(np.prod(g.content_size)))
    for i, head in enumerate(("road", "lane", "ego")):
        raw = "raw_ego" if head == "ego" else head
        probs = [g.content(getattr(p, head+"_prob")) for p in predictions]
        masks = [g.content(getattr(p, raw+"_mask")) for p in predictions]
        scores = [g.content(group[i][0, 0].cpu().numpy()) for group in logits]
        result[head] = dict(prob=differences(*probs), logits=differences(*scores),
                            flips=int(np.count_nonzero(masks[0] != masks[1])),
                            union=int(np.count_nonzero(masks[0] | masks[1])))
    result["constrained_flips"] = int(np.count_nonzero(a.constrained_ego_mask != b.constrained_ego_mask))
    masks = [g.content(m) for m in (a.road_mask, a.lane_mask, a.constrained_ego_mask)]
    result["fp32_digest"] = sha256(np.stack(masks).tobytes() +
                                   g.content(a.lane_prob)[masks[1]>0].tobytes()).hexdigest()
    return result


def guidance(p, engine):
    g = p.geometry
    args = list(map(g.content, (p.road_mask, p.lane_mask, p.constrained_ego_mask, p.lane_prob)))
    data = engine.process_frame(*args)
    row = decision(g.source_trajectory(data), g, args[0], args[2])
    row.update(blocked=data["ema_blocked"], deferred=data["lane_deferred"])
    return row


def run(model, folder):
    path, meta = checkpoint_identity(SimpleNamespace(arch="auto", weights=LR5 if model=="LR5" else None,
                                                    expected_sha256=SHA[model]))
    pipes = [ADASInferencePipeline(weights_path=path, device="cuda", benchmark_amp=amp)
             for amp in (False, True)]
    logits = []
    handles = [p.model.register_forward_hook(lambda m, x, y: logits.append(y)) for p in pipes]
    try:
        for video, count in ((None, 658), (CLIP, 251)):
            group = "video" if video else "still"
            rows = []
            for name, frame, _ in frames(DEFAULT_IMAGES, video, count):
                logits.clear()
                pred = [pipe.predict(frame) for pipe in pipes]
                row = compare(pred, logits)
                row["input"] = name
                if not video or not rows:
                    engines = {k: [TrajectoryEngine(p.geometry.content_size, .4 if video else 0.,
                                                    temporal=bool(video), reliable_guidance=k=="er")
                                   for p in pred] for k in ("tr", "er")}
                for policy, pair in engines.items():
                    row[policy] = [guidance(p, e) for p, e in zip(pred, pair, strict=True)]
                rows.append(row)
            if len(rows) != count:
                raise ValueError(group)
            with (folder/f"{model}_{group}.json").open("x") as out:
                json.dump(dict(checkpoint=meta, rows=rows), out, allow_nan=False)
            print(model, group, len(rows), flush=True)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if sha256(CLIP.read_bytes()).hexdigest() != CLIP_SHA or len(image_paths(DEFAULT_IMAGES, 659)) != 658:
        raise ValueError("Unexpected input set")
    folder.mkdir(parents=True, exist_ok=False)
    with inference_threads(1, "cuda"):
        for model in SHA:
            run(model, folder)
