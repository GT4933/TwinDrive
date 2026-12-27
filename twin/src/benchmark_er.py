"""Run the updated B1–B7 comparison on Windows AC power from project/."""
import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
from threading import Event, Thread
import time

from twin.src.benchmark import main as benchmark


def on_ac():
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise OSError("Cannot read power source")
    return status[0] == 1


def run(folder):
    clip = Path("outputs/r345/challenge.mp4")
    if hashlib.sha256(clip.read_bytes()).hexdigest() != "e91ddd5dcae65c2570bb2ee72d9b268c296f6893bf3eb68e7976b843e0e53a47":
        raise ValueError("Unexpected challenge clip")
    if not on_ac():
        raise RuntimeError("Use AC power for the comparison")
    folder.mkdir(parents=True, exist_ok=False)
    for tag in ("A_tr", "LR5_er", "LR5_tr", "A_er", "checkpoint_A", "checkpoint_LR5"):
        gc.collect()
        flags = ["--device", "cuda", "--report", str(folder / (tag + ".json"))]
        if "LR5" in tag:
            flags += ["--weights", "twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth",
                      "--expected-sha256", "a9cbad155f841563a92884938d8d5b42ece9ce73dc4ff2fd6d5bf057fb168995"]
        else:
            flags += ["--expected-sha256", "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6"]
        if tag.startswith("checkpoint"):
            flags += ["--samples", "128"]
        else:
            flags += ["--mode", "pipeline", "--video", str(clip)]
            if tag.endswith("_er"):
                flags.append("--er-guidance")
        print(tag, flush=True)
        measure(flags, folder / (tag + "_power.json"))


def measure(flags, path):
    start = time.monotonic()
    readings = []
    stop = Event()

    def sample():
        readings.append(dict(seconds=time.monotonic() - start, ac=on_ac()))

    def monitor():
        while not stop.wait(1):
            sample()

    sample()
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        benchmark(flags)
    finally:
        stop.set()
        thread.join()
        sample()
        path.write_text(json.dumps(readings), encoding="utf8")
    if not all(r["ac"] for r in readings):
        raise RuntimeError(f"Power changed during {path.stem}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
