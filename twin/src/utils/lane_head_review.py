"""Cross-check raw L4/L5 counts against LF5, then pair decoder probes by BDD group."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired(frames):
    groups, idx = np.unique([name.split("-")[0] for name in frames],return_inverse=True)
    samples = np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    def iou(mode):
        counts = np.array([[r[mode+"_"+k] for k in ("tp","fp","fn")] for r in frames.values()])
        grouped = np.zeros((len(groups),3))
        np.add.at(grouped,idx,counts)
        sums = grouped[samples].sum(1)
        return sums[:,0]/sums.sum(1)
    normal = iou("normal")
    return dict(groups=len(groups),delta_pp={m:np.percentile(100*(iou(m)-normal),[2.5,97.5]).tolist()
                for m in ("mean_f2","mean_f4","mean_f8","half_proxy")})


def review(dest,key):
    raw = json.loads((dest/(key+".json")).read_bytes())
    frames = raw["frames"]
    folder = Path("outputs/lf5_lane_diagnostics"+("" if key=="A" else "_lf2_seed42"))
    with (folder/"frames.csv").open(newline="") as f:
        refs = {r["name"]:r for r in csv.DictReader(f) if r["version"]=="g3_lane_v1"}
    if frames.keys()!=refs.keys() or len(frames)!=454:
        raise ValueError("Wrong LF5 population")
    for n,r in frames.items():
        if any(r["normal_"+k]!=int(refs[n][k]) for k in ("tp","fp","fn")):
            raise ValueError("LF5 mismatch "+n)
    with (folder/"paths.csv").open(newline="") as f:
        paths = list(csv.DictReader(f))
    if not {p["name"] for p in paths}<=frames.keys():
        raise ValueError("Invalid path population")
    path_stats = {}
    for category in ["all"]+sorted({p["category"] for p in paths}):
        selected = [p for p in paths if category=="all" or p["category"]==category]
        path_stats[category] = dict(paths=len(selected),
            missed=sum(float(p["covered_2px"])==0 for p in selected),
            coverage=sum(float(p["covered_2px"]) for p in selected)/sum(float(p["length_px"]) for p in selected),
            gaps=sum(int(p["internal_gaps_5px"]) for p in selected))
    m = raw["summary"]["means"]
    mass = {}
    for overlap in ("tv90","tv70","dice"):
        fg,bg = (m["focal_"+k]+m[overlap+"_"+k] for k in ("fg","bg"))
        mass[overlap] = fg/(fg+bg)
    phases = [f"{i}{j}" for i in range(2) for j in range(2)]
    return dict(paired=paired(frames),paths=path_stats,fg_share=mass,
                phase_recall=[m["hit_"+i]/m["gt_"+i] for i in phases],
                phase_pred=[m["pred_"+i]/sum(m["pred_"+j] for j in phases) for i in phases],
                row_recall={k:m[k+"_tp"]/m[k+"_gt"] for k in ("upper","lower")},
                recall_2px=sum(int(r["target_hit_2px"]) for r in refs.values())/
                           sum(int(r["target_pixels"]) for r in refs.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    dest = parser.parse_args().dest
    report = {key:review(dest,key) for key in ("A","LF2")}
    with (dest/"review.json").open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False)
