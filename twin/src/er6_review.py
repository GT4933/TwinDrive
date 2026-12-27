"""Validate ER6 artifacts and summarize safety checks and coverage costs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from twin.src.utils.tr_review import spans, opposed


def read(path):
    return json.loads(path.read_bytes())


def stills(path):
    rows = read(path)
    bdd = [r for n,r in rows.items() if n.startswith("bdd100k_")]
    if len(rows)!=658 or len(bdd)!=454:
        raise ValueError("Validation population mismatch")
    out = {}
    for phase in ("tr","er","disabled_ego"):
        active = [r[phase] for r in bdd if r[phase]["x"] is not None]
        ego = [d for d in active if d["mode"]=="EGO_LANE_FALLBACK"]
        out[phase] = dict(active=len(active),road_misses=sum(not d["road_hit"] for d in active),
                          ego_misses=sum(not d["ego_hit"] for d in active),
                          fallback=len(ego),fallback_misses=sum(not d["ego_hit"] for d in ego),
                          fallback_road_misses=sum(not d["road_hit"] for d in ego),
                          idd_active=sum(r[phase]["x"] is not None for n,r in rows.items()
                                         if n.startswith("idd_")))
    changes = {}
    for name,r in rows.items():
        a,b = r["tr"],r["er"]
        if b["x"] is not None and (a["mode"],a["x"],a["y"])!=(b["mode"],b["x"],b["y"]):
            raise ValueError("Unexpected replacement "+name)
        if a["mode"]!=b["mode"]:
            changes[name] = dict(mode=a["mode"],reason=b["veto"],road=a.get("road_hit"),ego=a.get("ego_hit"))
    out["suppressed"] = changes
    return out


def review(folder, model):
    summary = read(folder/"final_video"/(model+"_summary.json"))
    totals = Counter()
    longest = []
    opposition = {}
    with open("docs/g3_v3_clips.csv",newline="") as stream:
        entries = list(csv.DictReader(stream))
    for entry in entries:
        clip = entry["clip"]
        stem = Path(clip).stem
        rows = read(folder/"final_video"/f"{model}_{stem}.json")
        orig = ([f["production"] for f in read(Path("outputs/lr6/video")/(stem+".json"))["frames"]]
                if model=="LR5" else read(Path("outputs/tr/paired")/f"{model}_{stem}.json"))
        after = summary[clip]["after"]
        if after["direct_reversals"] or after["one_gap_flips"]:
            raise ValueError("Reversal "+clip)
        if len(rows)!=int(entry["frames"]) or len(rows)!=len(orig):
            raise ValueError(clip)
        totals["checked"] += len(rows)
        for d in rows:
            t = d["trace"]
            if t["final"]!=d["mode"] or t["veto"]!=d["veto"]:
                raise ValueError("Trace mismatch "+clip)
            if d["mode"].endswith("FALLBACK") and (
                    t["local_fill"]<.90 or not t["anchor_runs"] or not t["regions"]):
                raise ValueError("Unverified fallback "+clip)
        if entry["condition"]=="repeat":
            continue
        totals["pooled"] += len(rows)
        for i,(a,b) in enumerate(zip(orig,rows)):
            totals["gained"] += a["x"] is None and b["x"] is not None
            totals["lost"] += a["x"] is not None and b["x"] is None
            totals["recovered"] += bool(b["trace"].get("guard",{}).get("recovered"))
            if opposed(a,b):
                opposition.setdefault(clip,[]).append(i)
        longest.extend((j-i+1,clip,i,j) for i,j in spans(d["veto"]=="pending_transition" for d in rows))
    if totals["checked"]!=6496 or totals["pooled"]!=6245:
        raise ValueError("Video population mismatch")
    return dict(stills=stills(folder/"final_stills"/(model+".json")),video=totals,
                opposition=opposition,longest_pending=max(longest,default=None))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root = parser.parse_args().folder
    results = {k:review(root,k) for k in ("LR5","A","LF2")}
    with (root/"review.json").open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
