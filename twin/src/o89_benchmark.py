"""Paired CUDA benchmark on Windows AC. Run from project/."""
import argparse
import gc
from hashlib import sha256
from pathlib import Path

from twin.src.benchmark_er import measure
from twin.src.o1_latency import CLIP, ORDER, SHA

CLIP_SHA = "e91ddd5dcae65c2570bb2ee72d9b268c296f6893bf3eb68e7976b843e0e53a47"
LR5 = Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")


def run(folder):
    if sha256(CLIP.read_bytes()).hexdigest() != CLIP_SHA:
        raise ValueError(CLIP)
    folder.mkdir(parents=True, exist_ok=False)
    for i, tag in enumerate([*ORDER, "A", "LR5"]):
        model = tag.split("_")[0]
        flags = ["--device", "cuda", "--cpu-threads", "1", "--expected-sha256", SHA[model]]
        if model == "LR5":
            flags += ["--weights", str(LR5)]
        if tag == model:
            flags += ["--samples", "128"]
        else:
            flags += ["--mode", "pipeline", "--video", str(CLIP)]
            if tag.endswith("_er"):
                flags += ["--er-guidance"]
        for amp in (i % 2, 1 - i % 2):
            gc.collect()
            name = tag + ("_amp" if amp else "_fp32")
            print(name, flush=True)
            measure(flags + (["--amp"] if amp else []) + ["--report", str(folder/(name+".json"))],
                    folder/(name+"_power.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
