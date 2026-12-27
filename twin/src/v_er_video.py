"""V3 TR/ER replay and policy-matched no-EMA controls."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np

from twin.src.lr6_compare import catalog, trio, load
from twin.src.evaluate_tr import CACHE, FrameGeometry, TrajectoryEngine, decision, stats
from twin.src.utils.temporal_metrics import summarize, compare, episodes, opposite
from twin.src.utils.tr_review import spans
from twin.src.v3_capture import digest

ER = Path("outputs/er6/final_video")
KEYS = ("A","LR5")


def replay(folder, key, er):
    cv2.setNumThreads(1)
    tag = key+("_er" if er else "_tr")
    folder.mkdir(exist_ok=True,parents=True)
    paths = {p.name:p for d in ("r345","v3/clips","v3/road","v3/weather")
             for p in (Path("outputs")/d).glob("*.mp4")}
    clips = {}
    for entry in catalog():
        clip = entry["clip"]
        name = key+"_"+Path(clip).stem
        ref = trio(entry)[key]
        if digest(paths[clip])!=entry["sha256"]:
            raise ValueError(clip)
        expected = load(ER/(name+".json")) if er else [r["production"] for r in ref["frames"]]
        with np.load(CACHE/(name+".npz"),allow_pickle=False) as z:
            if z["checkpoint"]!=ref["checkpoint"] or z["source"]!=ref["sha256"]:
                raise ValueError(name)
            masks,values,width = z["masks"],z["values"],int(z["width"])
        g = FrameGeometry.for_frame(np.empty((*ref["size"][::-1],3),np.uint8),"letterbox")
        if g.content_size!=(width,masks.shape[2]) or len(expected)!=int(entry["frames"]):
            raise ValueError(name)
        engines = [TrajectoryEngine(g.content_size,a,temporal=True,reliable_guidance=er)
                   for a in (.4,0.)]
        index = 0
        previous = None
        rows = []
        for i,(bits,old,r) in enumerate(zip(masks,expected,ref["frames"],strict=True)):
            road,lane,ego = np.unpackbits(bits,axis=-1,count=width)
            end = index+int(lane.sum())
            prob = np.zeros_like(lane,dtype=np.float32)
            prob[lane>0] = values[index:end]
            index = end
            row = {"frame":i}
            if previous is not None:
                for k,a,b in zip(("road","lane","ego"),previous,(road,lane,ego)):
                    union = cv2.countNonZero(a|b)
                    value = cv2.countNonZero(a&b)/union if union else None
                    if value!=r[k+"_iou"]:
                        raise ValueError((name,i,k))
                    row[k+"_iou"] = value
            previous = road,lane,ego
            for label,engine in zip(("production","no_ema"),engines):
                data = engine.process_frame(road,lane,ego,prob)
                d = decision(g.source_trajectory(data),g,road,ego)
                d.update(deferred=data["lane_deferred"],blocked=data["ema_blocked"])
                if label=="production":
                    for k,v in d.items():
                        if v!=old[k] and not (isinstance(v,float) and old[k]!=None
                                             and math.isclose(v,old[k],abs_tol=1e-6)):
                            raise ValueError((name,i,k,v,old[k]))
                row[label] = d
            rows.append(row)
        if index!=len(values):
            raise ValueError(name)
        clips[clip] = dict(clip=clip,frames=rows,fps=ref["fps"],sha256=ref["sha256"],
                           checkpoint=ref["checkpoint"])
        print(tag,clip,flush=True)
    with (folder/(tag+".json")).open("x") as f:
        json.dump(clips,f,allow_nan=False)


def review(folder):
    entries = catalog()
    tags = [m+"_"+p for m in KEYS for p in ("tr","er")]
    data = {k:load(folder/(k+".json")) for k in tags}
    groups = defaultdict(list)
    reports = {m:load(ER/(m+"_summary.json")) for m in KEYS}
    results = {}
    for entry in entries:
        name = entry["clip"]
        groups[name].append(name)
        if entry["condition"]!="repeat":
            groups[entry["condition"]].append(name)
            groups["pooled"].append(name)
        for tag in tags:
            c = data[tag][name]
            if c["sha256"]!=entry["sha256"] or len(c["frames"])!=int(entry["frames"]):
                raise ValueError(name)
    if len(entries)!=22 or len(set(groups["pooled"]))!=21:
        raise ValueError("Catalog changed")
    for group,names in groups.items():
        out = results[group] = {}
        for tag in tags:
            model,policy = tag.split("_")
            clips = [data[tag][n] for n in names]
            actual = stats(clips)
            expected = reports[model][group]["before" if policy=="tr" else "after"]
            if actual!=expected or actual["direct_reversals"] or actual["one_gap_flips"]:
                raise ValueError((tag,group))
            control = summarize(clips,"no_ema")
            actual.update(summarize(clips))
            actual["no_ema"] = {k:v for k,v in control.items() if not k.startswith("matched_")}
            actual["gaps"] = [dict(clip=c["clip"],**g) for c in clips
                              for g in episodes(c["frames"],c["fps"],"production")]
            out[tag] = actual
        for a,b in (("A_tr","LR5_tr"),("A_er","LR5_er"),("A_tr","A_er"),("LR5_tr","LR5_er")):
            pairs = [(data[a][n],data[b][n]) for n in names]
            comparison = compare(pairs)
            comparison["opposing_runs"] = [(x["clip"],i,j) for x,y in pairs for i,j in
                spans(opposite(r["production"],s["production"])
                      for r,s in zip(x["frames"],y["frames"],strict=True))]
            out[a+"_vs_"+b] = comparison
    with (folder/"video_summary.json").open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--model",choices=KEYS)
    parser.add_argument("--er",action="store_true")
    args = parser.parse_args()
    if args.model:
        replay(args.folder,args.model,args.er)
    else:
        review(args.folder)
