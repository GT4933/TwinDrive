"""O2–O3 paired real-video comparison. Use a fresh folder from project/."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from twin.src.o1_latency import CLIP, ORDER, SHA
from twin.src.benchmark_er import on_ac
from src.utils import pipeline_benchmark as pb
from src.utils.benchmarking import environment


def run(folder, counts, reverse=False):
    folder.mkdir(parents=True, exist_ok=False)
    for i, threads in enumerate(counts):
        torch.set_num_threads(threads)
        for tag in (ORDER[::-1] if (i % 2) != reverse else ORDER):
            model, policy = tag.split("_")
            ref = json.loads(Path(f"outputs/v_er/{tag}.json").read_text())[CLIP.name]
            if hashlib.sha256(CLIP.read_bytes()).hexdigest() != ref["sha256"]:
                raise ValueError(CLIP)
            weights = None if model == "A" else Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")
            path, meta = pb.checkpoint_identity(argparse.Namespace(weights=weights, arch="auto",
                                                                   expected_sha256=SHA[model]))
            device = torch.device("cuda")
            pipe = pb.ADASInferencePipeline(weights_path=path, device=device, arch="auto", temporal=True,
                                            ema_alpha=.4, resize_mode="letterbox", warmup=10,
                                            reliable_guidance=policy=="er", metadata=meta)
            with pb.fp32_evaluation(device):
                env = environment(device)
            out = dict(tag=tag, checkpoint=meta, environment=env, passes={})
            for mode in ("headless", "hud", "video"):
                if not on_ac():
                    raise RuntimeError("AC required")
                with TemporaryDirectory() as tmp:
                    target = Path(tmp)/"out.mp4" if mode=="video" else None
                    result = pb.run_pass(pipe, CLIP, mode, target)
                if not on_ac():
                    raise RuntimeError("AC interrupted")
                for r, old in zip(result["frame_ms"], ref["frames"], strict=True):
                    d = old["production"]
                    if (r["mode"], r["direction"], r["offset_normalized"]) != (d["mode"], d["direction"], d["offset"]):
                        raise ValueError(tag, mode, r["frame"])
                out["passes"][mode] = result
                print(threads, tag, mode, round(result["fps"], 2), flush=True)
            (folder/f"{threads}_{tag}.json").write_text(json.dumps(out, allow_nan=False))
            del pipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("counts", nargs="+", type=int)
    parser.add_argument("--reverse", action="store_true")
    run(**vars(parser.parse_args()))
