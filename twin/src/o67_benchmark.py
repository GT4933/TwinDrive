"""Counterbalanced offline I/O trials on the O1 clip. Run from project/ on Windows AC."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import torch

from twin.src.o1_latency import CLIP, ORDER, SHA
from twin.src.benchmark_er import on_ac
from src.utils import pipeline_benchmark as pb
from src.utils.inference_options import inference_threads


def decoded_hashes(path):
    cap = cv2.VideoCapture(str(path))
    try:
        hashes = []
        while True:
            ok, frame = cap.read()
            if not ok:
                return hashes
            hashes.append(sha256(frame).hexdigest())
    finally:
        cap.release()


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    source_hash = sha256(CLIP.read_bytes()).hexdigest()
    for i, tag in enumerate(ORDER):
        model, policy = tag.split("_")
        ref = json.loads(Path(f"outputs/v_er/{tag}.json").read_text())[CLIP.name]
        if source_hash != ref["sha256"] or ref["checkpoint"] != SHA[model]:
            raise ValueError(tag)
        weights = None if model == "A" else Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")
        path, meta = pb.checkpoint_identity(argparse.Namespace(weights=weights, arch="auto",
                                                                expected_sha256=SHA[model]))
        pipe = pb.ADASInferencePipeline(weights_path=path, device=device, temporal=True, ema_alpha=.4,
                                        reliable_guidance=policy=="er", warmup=10, metadata=meta)
        with pb.fp32_evaluation(device):
            env = pb.environment(device)
        # Keep model timing real, freezing only text that would otherwise change pixels.
        draw = pipe.hud_visualizer.draw_hud
        def fixed(*args, **kwargs):
            kwargs["fps"] = 25.
            return draw(*args, **kwargs)

        baseline = None
        with patch.object(pipe.hud_visualizer, "draw_hud", fixed):
            for pos in (0, 1, 3, 2):
                decode, encode = divmod((i+pos) % 4, 2)
                if not on_ac():
                    raise RuntimeError("AC required")
                with TemporaryDirectory() as tmp:
                    target = Path(tmp)/"output.mp4"
                    result = pb.run_pass(pipe, CLIP, "video", target, decode_depth=decode, encode_depth=encode)
                    if not on_ac():
                        raise RuntimeError("Power changed")
                    hashes = decoded_hashes(target)
                    if len(hashes) != len(ref["frames"]) or (baseline is not None and hashes != baseline):
                        raise ValueError((tag, "decoded frames"))
                    baseline = hashes
                    for row, old in zip(result["frame_ms"], ref["frames"], strict=True):
                        prod = old["production"]
                        if (row["frame"],row["mode"],row["direction"],row["offset_normalized"]) != (
                                old["frame"],prod["mode"],prod["direction"],prod["offset"]):
                            raise ValueError((tag, row["frame"]))
                    report = dict(tag=tag, checkpoint=meta, source_hash=source_hash, environment=env,
                                  decoded=hashes, bytes_written=target.stat().st_size, video=result)
                    (folder/f"{tag}_{decode}{encode}.json").write_text(json.dumps(report, allow_nan=False))
                    print(tag, decode, encode, round(result["fps"],2), result["frame_latency_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    with inference_threads(1, "cuda"):
        run(parser.parse_args().folder)
