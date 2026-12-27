"""Capture the selected LR5 checkpoint with the current TR pipeline on the V3 catalog."""
import json
from pathlib import Path
import cv2
import torch
from twin.src.tr_capture import catalog, BASE
from twin.src.v3_capture import capture, digest, ADASInferencePipeline

ROOT = Path("outputs/lr6")
RUN = Path("twin/weights_v2lf_run_lr5_tv70_seed42")
WEIGHTS = RUN/"best_model.pth"
EXPECTED = "a9cbad155f841563a92884938d8d5b42ece9ce73dc4ff2fd6d5bf057fb168995"


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = ROOT/"video"
    dest.mkdir(parents=True,exist_ok=True)
    paths = {p.name:p for folder in ("r345","v3/clips","v3/road","v3/weather")
             for p in (Path("outputs")/folder).glob("*.mp4")}
    if digest(WEIGHTS)!=EXPECTED:
        raise ValueError("LR5 checkpoint changed")
    pipe = ADASInferencePipeline(weights_path=WEIGHTS,temporal=True,ema_alpha=.4,use_ego=True,
                                 stable_promotion=False)  # frozen pre-ER5 policy
    for entry in catalog():
        path = paths[entry["clip"]]
        target = dest/(path.stem+".json")
        if digest(path)!=entry["sha256"]:
            raise ValueError(path)
        if target.exists():
            continue
        ref = json.loads((BASE/entry["capture"]/("A_"+path.stem+".json")).read_bytes())
        result = capture(pipe,path,current_tr=True)
        if (result["fps"]!=float(entry["fps"]) or list(result["size"])!=ref["size"]
                or len(result["frames"])!=int(entry["frames"]) or digest(path)!=entry["sha256"]
                or digest(WEIGHTS)!=EXPECTED):
            raise ValueError(path)
        for a,b in zip(ref["frames"],result["frames"],strict=True):
            if a["gray_sha256"]!=b["gray_sha256"]:
                raise ValueError("Frame mismatch")
        result.update(model="LR5",checkpoint=EXPECTED,clip=path.name,sha256=entry["sha256"],
                      device=str(pipe.device),alpha=.4,thresholds=[pipe.road_thresh,pipe.lane_thresh,pipe.ego_thresh])
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(result,allow_nan=False))
        temp.replace(target)
        print(path.stem,len(result["frames"]),flush=True)


if __name__=="__main__":
    main()
