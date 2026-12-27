"""Replay legacy and current trajectory policies on identical checkpoint inputs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np

from twin.src.tr_capture import BASE, CACHE, catalog
from twin.src.evaluate_temporal import validate_pair
from twin.src.v3_capture import decision, TrajectoryEngine
from twin.src.utils.temporal_metrics import episodes, summarize, compare
from src.utils.frame_geometry import FrameGeometry


def replay(ref, path, *, er5=False, er6=False):
    with np.load(path, allow_pickle=False) as cache:
        if cache["checkpoint"] != ref["checkpoint"] or cache["source"] != ref["sha256"]:
            raise ValueError("Wrong prediction cache")
        masks, values, width = cache["masks"], cache["values"], int(cache["width"])
    w, h = ref["size"]
    g = FrameGeometry.for_frame(np.empty((h,w,3),np.uint8),"letterbox")
    if g.content_size != (width,masks.shape[2]):
        raise ValueError("Incorrect trajectory geometry")
    er5 = er5 or er6
    engines = [TrajectoryEngine(g.content_size, .4, temporal=True, legacy_v3=old and not er5,
                                reliable_guidance=er6 and not old,
                                stable_promotion=er5 and not old, diagnostics=er5 and not old)
               for old in (True,False)]
    index = 0
    rows = []
    previous = None
    for row, bits in zip(ref["frames"], masks, strict=True):
        road,lane,ego = np.unpackbits(bits,axis=-1,count=width)
        prob = np.zeros_like(lane,dtype=np.float32)
        end = index + int(lane.sum())
        prob[lane>0] = values[index:end]
        index = end
        if previous is not None:
            for k, a, b in zip(("road","lane","ego"), previous, (road,lane,ego)):
                union = cv2.countNonZero(a | b)
                if (cv2.countNonZero(a & b)/union if union else None) != row[k+"_iou"]:
                    raise ValueError(f"Mask mismatch {path} {row['frame']} {k}")
        previous = road,lane,ego
        for engine in engines:
            data = engine.process_frame(road,lane,ego,prob)
            d = decision(g.source_trajectory(data),g,road,ego)
            if engine is engines[0]:
                if er5:
                    d.update(deferred=data["lane_deferred"], blocked=data["ema_blocked"])
                old = row["production"]
                for k,v in old.items():
                    if v != d[k] and not (isinstance(v,float) and d[k] is not None
                                          and math.isclose(v,d[k],abs_tol=1e-6)):
                        raise ValueError(f"Baseline mismatch {path} {row['frame']} {k}")
            else:
                d.update(deferred=data["lane_deferred"], blocked=data["ema_blocked"])
                if er5:
                    d["trace"] = data["diagnostics"]
                rows.append(dict(row, production=d))
    if index != len(values):
        raise ValueError("Extra lane probabilities")
    return dict(ref,frames=rows)


def stats(clips):
    out = summarize(clips)
    # The historical no-EMA stream belongs to V3 only.
    for key in list(out):
        if key.startswith("matched_"):
            del out[key]
    out["one_gap_flips"] = sum(g["reversal"] and g["frames"]==1 for c in clips
                                for g in episodes(c["frames"],c["fps"],"production"))
    for k in ("deferred","blocked"):
        out[k] = sum(r["production"].get(k,False) for c in clips for r in c["frames"])
    return out


def evaluate(dest):
    dest.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    groups = defaultdict(list)
    entries = catalog()
    if len({e["clip"] for e in entries}) != len(entries) or len(entries)!=22:
        raise ValueError("Incomplete V3 catalog")
    for e in entries:
        stem = Path(e["clip"]).stem
        names = [f"{key}_{stem}" for key in ("A","LF2")]
        old = [json.loads((BASE/e["capture"]/(n+".json")).read_bytes()) for n in names]
        validate_pair(e,old)
        new = [replay(c,CACHE/(n+".npz")) for c,n in zip(old,names)]
        for n,c in zip(names,new):
            (dest/(n+".json")).write_text(json.dumps([r["production"] for r in c["frames"]],allow_nan=False))
        print(stem,flush=True)
        groups[stem].append((old,new))
        if e["condition"]!="repeat":
            groups["pooled"].append((old,new))
            groups[e["condition"]].append((old,new))
    summary = {}
    for group, samples in groups.items():
        summary[group] = {}
        for phase, pairs in zip(("v3","tr"), zip(*samples)):
            result = {"agreement":compare(pairs)}
            for key,clips in zip(("A","LF2"),zip(*pairs)):
                result[key] = stats(clips)
                if result[key]["direct_reversals"]:
                    raise ValueError(f"Direct reversal in {group}")
            summary[group][phase] = result
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    evaluate(parser.parse_args().dest)
