"""Validate the frozen V3 captures and summarize paired temporal behaviour."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

from twin.src.utils.temporal_metrics import compare, episodes, summarize
from twin.src.evaluate_semantic import MODELS


def validate_pair(entry, pair):
    for key,clip in zip(("A","LF2"),pair,strict=True):
        if (clip["model"]!=key or clip["checkpoint"]!=MODELS[key][1] or clip["clip"]!=entry["clip"]
                or clip["sha256"]!=entry["sha256"] or clip["fps"]!=float(entry["fps"])
                or len(clip["frames"])!=int(entry["frames"]) or clip["alpha"]!=.4
                or clip["thresholds"]!=[.5,.5,.5] or clip["size"]!=pair[0]["size"]):
            raise ValueError(f"Unexpected capture identity {entry['clip']}")
        for i,row in enumerate(clip["frames"]):
            if row["frame"]!=i or row["gray_sha256"]!=pair[0]["frames"][i]["gray_sha256"]:
                raise ValueError(f"Unpaired frame {i}")
            for setting in ("production","no_ema"):
                d = row[setting]
                active = d["mode"] in ("LANE_GUIDANCE","EGO_LANE_FALLBACK","UNMARKED_CORRIDOR_FALLBACK")
                if any((d[k] is not None)!=active for k in ("x","y","offset")) or (
                        active != (d["direction"]!="UNKNOWN")):
                    raise ValueError("Stale or incomplete target")


def verify_r5(clip, previous):
    checked = 0
    for row in clip["frames"]:
        old = previous.pop((clip["model"],clip["clip"],row["frame"]))
        new = row["production"]
        if old["mode"]!=new["mode"] or old["direction"]!=new["direction"]:
            raise ValueError("R5 mode or direction changed")
        for k,v in (("lane_center_x","x"),("ref_y","y")):
            if old[k] and not math.isclose(float(old[k]),new[v],abs_tol=1e-6):
                raise ValueError("R5 target changed")
        checked += 1
    return checked


def report(pairs):
    out = {"agreement":compare(pairs)}
    for i,key in enumerate(("A","LF2")):
        clips = [p[i] for p in pairs]
        out[key] = {k:summarize(clips,k) for k in ("production","no_ema")}
    return out


def evaluate(root):
    with Path("docs/g3_v3_clips.csv").open(newline="") as f:
        catalog = list(csv.DictReader(f))
    with Path("outputs/r345/final/frames.csv").open(newline="") as f:
        old = {(r["model"],r["clip"],int(r["frame"])):r for r in csv.DictReader(f) if r["ego"]=="1"}
    clips, groups, gaps = {},defaultdict(list),[]
    checked = 0
    for entry in catalog:
        name = entry["clip"]
        pair = [json.loads((root/entry["capture"]/f"{key}_{Path(name).stem}.json").read_bytes())
                for key in ("A","LF2")]
        validate_pair(entry,pair)
        if name in clips:
            raise ValueError("Duplicate clip")
        clips[name] = report([pair])
        for clip in pair:
            if (clip["model"],name,0) in old:
                checked += verify_r5(clip,old)
            for gap in episodes(clip["frames"],clip["fps"],"production"):
                gaps.append(dict(clip=name,model=clip["model"],**gap))
        group = entry["condition"]
        if group!="repeat":
            groups["pooled"].append(pair)
            groups[group].append(pair)
            if group.startswith("night_"):
                groups["night"].append(pair)
    if old or checked!=2306 or len(clips)!=22:
        raise ValueError("Incomplete V3 or R5 population")
    return dict(r5_checked=checked,clips=clips,groups={g:report(p) for g,p in groups.items()},gaps=gaps)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root = parser.parse_args().folder
    result = evaluate(root)
    with (root/"summary.json").open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print("R5 checks",result["r5_checked"],"clips",len(result["clips"]))

