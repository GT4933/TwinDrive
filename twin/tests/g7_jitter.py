"""Controlled jitter and dropout replay on BDD validation images. No training."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.tests.inference_regression import ObservedPipeline, REFERENCE, VAL, digest, CHECKPOINT_SHA
from twin.src.postprocess.trajectory import TrajectoryEngine


def run(output):
    torch.set_num_threads(1)
    files = sorted((VAL / "images").glob("bdd*.png"))
    assert len(files) == 454
    lf = REFERENCE.parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth"
    assert digest(REFERENCE) == CHECKPOINT_SHA
    assert digest(lf) == "b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7"
    with (output / "jitter.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("model,name,ego,step,dx,mode,raw,ema,raw_direction,ema_direction,raw_hit,ema_hit,rejection".split(","))
        for model, path in [("A", REFERENCE), ("LF2", lf)]:
            pipe = ObservedPipeline(weights_path=path, use_ego=True)
            for file in files[::12]:
                image = cv2.imread(str(file))
                gt = cv2.imread(str(VAL / "masks_ego" / file.name), 0)
                engines = [TrajectoryEngine(ema_alpha=.4) for _ in range(2)]
                for j, dx in enumerate([0, 2, -2, 3, -3, 1, -1, 0]):
                    frame = cv2.warpAffine(image, np.float32([[1,0,dx],[0,1,0]]),
                                           (640,360), borderMode=cv2.BORDER_REPLICATE)
                    p = pipe.predict(frame)
                    for enabled, engine in enumerate(engines):
                        args = (p.road_mask, p.lane_mask, p.constrained_ego_mask if enabled else None, p.lane_prob)
                        a = TrajectoryEngine().process_frame(*args)
                        previous = engine._ema_mode
                        b = engine.process_frame(*args)
                        if b["guidance_rejection"] == "pending_transition":
                            assert b["offset_cm"] is None and b["mode"] == "DRIVABLE_AREA_ONLY"
                            a = b
                        else:
                            assert a["mode"] == b["mode"]
                        if previous != b["mode"]:
                            assert a["lane_center_x"] == b["lane_center_x"]
                        def point(d):
                            if d["offset_normalized"] is None:
                                assert d["direction"] == "UNKNOWN"
                                return None, None
                            x, y = round(d["lane_center_x"]), round(d["ref_y"])
                            assert p.road_mask[y,x] and abs(d["offset_normalized"]) <= 1.5
                            if d["mode"] == "EGO_LANE_FALLBACK":
                                assert p.constrained_ego_mask[y,x]
                            if d["mode"] == "LANE_GUIDANCE":
                                assert abs(d["offset_normalized"]) <= .75
                            # Preserve the historical G7 comparison scale, including centroids.
                            return d["offset_normalized"] * 187.5, int(0 <= x-dx < 640 and gt[y,x-dx]>0)
                        x, h = point(a)
                        z, k = point(b)
                        writer.writerow([model,file.name,enabled,j,dx,a["mode"],x,z,a["direction"],b["direction"],h,k,
                                         b["guidance_rejection"]])
                for enabled, engine in enumerate(engines):
                    blank = np.zeros_like(p.road_mask)
                    assert engine.process_frame(blank, blank)["mode"] == "NO_DETECTION"
                    assert engine._ema_offset is None
                    args = (p.road_mask, p.lane_mask, p.constrained_ego_mask if enabled else None, p.lane_prob)
                    assert engine.process_frame(*args)["lane_center_x"] == TrajectoryEngine().process_frame(*args)["lane_center_x"]
            print(model, "jitter passed", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
