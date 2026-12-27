"""V3 paired temporal evaluation on continuous clips. Run as a module from project."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.src.evaluate_semantic import MODELS
from src.infer import ADASInferencePipeline, TrajectoryEngine
from src.utils.benchmark_metrics import MemoryTrace
from src.utils.inference_io import video_rate
from src.utils.inference_options import DEFAULT_SMOOTHING


def digest(path):
    with path.open("rb") as f:
        return sha256_stream(f)


def sha256_stream(f):
    h = sha256()
    for data in iter(lambda: f.read(1024*1024), b""):
        h.update(data)
    return h.hexdigest()


def decision(data, geometry, road, ego):
    """Record the displayed point in unpadded model coordinates for replay."""
    x, y = data["lane_center_x"], data["ref_y"]
    if x is None:
        if data["direction"] != "UNKNOWN" or any(data[k] is not None for k in (
                "ref_y", "offset_px", "offset_cm", "offset_normalized")):
            raise ValueError("Stale guidance")
    else:
        x,y = [(v+.5)*c/s-.5 for v,c,s in zip((x,y),geometry.content_size,geometry.source_size)]
        if not (0 <= round(x) < road.shape[1] and 0 <= round(y) < road.shape[0] and road[round(y),round(x)]):
            raise ValueError("Unsupported target")
        if data["mode"]=="EGO_LANE_FALLBACK" and not ego[round(y),round(x)]:
            raise ValueError("Unsupported ego fallback")
        if not math.isfinite(data["offset_normalized"]):
            raise ValueError("Invalid normalized offset")
    return dict(x=x,y=y,offset=data["offset_normalized"],direction=data["direction"],mode=data["mode"],
                veto=data["guidance_rejection"],reason=data["lane_rejection"])


def capture(pipe, path, *, current_tr=False):
    pipe.trajectory_engine.reset()
    cap = cv2.VideoCapture(str(path))
    rows = []
    previous = None
    try:
        rate = video_rate(cap,path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            raise ValueError(f"Missing frame count {path}")
        with MemoryTrace(pipe.device) as trace:
            for i in range(n):
                ok,frame = cap.read()
                if not ok or frame is None:
                    raise ValueError(f"Missing {path} frame {i}")
                p,data = pipe.analyze(frame)
                g = p.geometry
                if i == 0:
                    size = g.source_size
                    control = TrajectoryEngine(image_shape=g.content_size,ema_alpha=0.,temporal=True,
                                               legacy_v3=not current_tr,
                                               stable_promotion=pipe.trajectory_engine.stable_promotion)
                if size != g.source_size:
                    raise ValueError("Changing geometry within clip")
                road,lane,ego,prob = map(g.content,(p.road_mask,p.lane_mask,p.constrained_ego_mask,p.lane_prob))
                other = g.source_trajectory(control.process_frame(road,lane,ego,prob))
                gray = cv2.cvtColor(cv2.resize(frame,(160,90),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                row = dict(frame=i, brightness=float(gray.mean()), contrast=float(gray.std()),
                           highlights=float((gray>=250).mean()), gray_sha256=sha256(gray).hexdigest(),
                           production=decision(data,g,road,ego), no_ema=decision(other,g,road,ego))
                if current_tr:
                    row["production"].update(deferred=data["lane_deferred"], blocked=data["ema_blocked"])
                masks = dict(road=road,lane=lane,ego=ego)
                if previous is not None:
                    for name,mask in masks.items():
                        union = cv2.countNonZero(mask | previous[name])
                        row[name+"_iou"] = cv2.countNonZero(mask & previous[name])/union if union else None
                previous = masks
                rows.append(row)
                if (i+1)%500==0:
                    print(path.name,i+1,flush=True)
            if cap.read()[0]:
                raise ValueError("Extra video frames")
    finally:
        cap.release()
    return dict(fps=rate,size=size,frames=rows,memory=trace.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("clips",nargs="+",type=Path)
    args = parser.parse_args()
    if len({p.stem for p in args.clips})!=len(args.clips):
        raise ValueError("Duplicate clip stems")
    args.folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for key in ("A","LF2"):
        run,expected = MODELS[key]
        weights = Path(f"twin/weights_v2lf_run_{run}_seed42/best_model.pth")
        if digest(weights)!=expected:
            raise ValueError("Checkpoint mismatch")
        pipe = ADASInferencePipeline(weights_path=weights,temporal=True,ema_alpha=DEFAULT_SMOOTHING,
                                     use_ego=True,legacy_v3=True)
        for path in args.clips:
            source = digest(path)
            record = capture(pipe,path)
            if digest(path)!=source or digest(weights)!=expected:
                raise ValueError("Input changed")
            record.update(model=key,checkpoint=expected,clip=path.name,sha256=source,device=str(pipe.device),
                          alpha=DEFAULT_SMOOTHING,thresholds=[pipe.road_thresh,pipe.lane_thresh,pipe.ego_thresh])
            with (args.folder/f"{key}_{path.stem}.json").open("x",encoding="utf-8") as out:
                json.dump(record,out,allow_nan=False)
            print(key,path.name,len(record["frames"]),flush=True)
        del pipe


if __name__=="__main__":
    main()

