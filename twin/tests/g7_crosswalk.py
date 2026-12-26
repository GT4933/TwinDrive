"""Reproduce the largest G7 mode switch and check both MP4 pipelines."""
import csv
import tempfile
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from twin.tests.inference_regression import ObservedPipeline, REFERENCE, VAL
from twin.src.infer import run_video_inference


def run(root):
    torch.set_num_threads(1)
    frame = cv2.imread(str(VAL / "images/bdd100k_c7d8260d-e1f6b3f8.png"))
    lf = REFERENCE.parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth"
    shifts = [0, 2, -2, 3, -3, 1, -1]
    frames = [cv2.warpAffine(frame, np.float32([[1,0,x],[0,1,0]]), (640,360),
                             borderMode=cv2.BORDER_REPLICATE) for x in shifts]
    with tempfile.TemporaryDirectory() as tmp, (root / "crosswalk.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("model,shift,mode,lane_rejection,sides,x,y,offset,direction,ego_overlap,rejection".split(","))
        source = Path(tmp) / "source.mp4"
        video = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640,360))
        try:
            assert video.isOpened()
            for image in frames:
                video.write(image)
        finally:
            video.release()
        for model, path in [("A",REFERENCE), ("LF2",lf)]:
            pipe = ObservedPipeline(weights_path=path, use_ego=True, temporal=True)
            for dx, image in zip(shifts, frames):
                _, result, _ = pipe.process_image(image)
                pred = pipe.last
                fits = pipe.trajectory_engine._boundaries(pred.lane_mask, pred.lane_prob)
                x, y = result["lane_center_x"], result["ref_y"]
                if x is not None:
                    x = round(x)
                writer.writerow([model, dx, result["mode"], result["lane_rejection"], "+".join(fits),
                                 x, y, result["offset_cm"], result["direction"],
                                 None if x is None else int(pred.constrained_ego_mask[round(y),x]),
                                 result["guidance_rejection"]])
            target = Path(tmp) / (model + ".mp4")
            run_video_inference(source, target, weights_path=path, ema_alpha=.4, use_ego=True)
            cap = cv2.VideoCapture(str(target))
            try:
                assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < .01
                for _ in frames:
                    ok, hud = cap.read()
                    assert ok and hud.shape == frame.shape
                assert not cap.read()[0]
            finally:
                cap.release()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
