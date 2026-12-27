"""Freeze only the inputs read by the trajectory engine on the V3 videos."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.src.v3_capture import ADASInferencePipeline, MODELS, digest

BASE = Path("outputs/v3")
CACHE = Path("outputs/tr/inputs")


def catalog():
    with open("docs/g3_v3_clips.csv", newline="") as f:
        return list(csv.DictReader(f))


def capture(*, lr5=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {p.name:p for folder in ("r345","v3/clips","v3/road","v3/weather")
             for p in (Path("outputs")/folder).glob("*.mp4")}
    for model in (("LR5",) if lr5 else ("A","LF2")):
        if lr5:
            from twin.src.lr6_video import ROOT, WEIGHTS, EXPECTED
            weights, expected = WEIGHTS, EXPECTED
        else:
            run, expected = MODELS[model]
            weights = Path(f"twin/weights_v2lf_run_{run}_seed42/best_model.pth")
        if digest(weights) != expected:
            raise ValueError("Checkpoint mismatch")
        pipe = ADASInferencePipeline(weights_path=weights, temporal=True, use_ego=True)
        for entry in catalog():
            path = paths[entry["clip"]]
            key = f"{model}_{path.stem}"
            dest = CACHE/(key+".npz")
            if dest.exists():
                continue
            reference = ROOT/"video"/(path.stem+".json") if lr5 else BASE/entry["capture"]/(key+".json")
            ref = json.loads(reference.read_bytes())
            if digest(path) != entry["sha256"] or ref["checkpoint"] != expected:
                raise ValueError(key)
            cap = cv2.VideoCapture(str(path))
            masks, values = [], []
            try:
                for row in ref["frames"]:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Truncated video")
                    gray = cv2.cvtColor(cv2.resize(frame,(160,90),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                    if sha256(gray).hexdigest() != row["gray_sha256"]:
                        raise ValueError("Frame identity mismatch")
                    p = pipe.predict(frame)
                    road, lane, ego, prob = map(p.geometry.content, (
                        p.road_mask,p.lane_mask,p.constrained_ego_mask,p.lane_prob))
                    masks.append(np.packbits([road,lane,ego],axis=-1))
                    values.append(prob[lane > 0])
                if cap.read()[0]:
                    raise ValueError("Extra frames")
            finally:
                cap.release()
            tmp = dest.with_suffix(".partial.npz")
            np.savez(tmp, masks=masks, values=np.concatenate(values), width=lane.shape[1],
                     checkpoint=expected, source=entry["sha256"])
            tmp.replace(dest)
            print(key,len(masks),flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr5", action="store_true")
    capture(lr5=parser.parse_args().lr5)
