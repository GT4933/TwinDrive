"""Compare ER5 promotion against frozen TR decisions on matched video masks."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import cv2

from twin.src.evaluate_tr import CACHE, replay, stats
from twin.src.lr6_compare import catalog, trio, KEYS, load, ROOT


def evaluate(dest, keys, *, er6=False):
    cv2.setNumThreads(1)
    dest.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    original = load(ROOT/"temporal.json")
    entries = catalog()
    if len({e["clip"] for e in entries}) != 22 or len(entries) != 22:
        raise ValueError("Incomplete video catalog")
    for entry in entries:
        refs = trio(entry)
        for key in keys:
            name = key+"_"+Path(entry["clip"]).stem
            ref = refs[key]
            result = replay(ref, CACHE/(name+".npz"), er5=True, er6=er6)
            with (dest/(name+".json")).open("x") as f:
                json.dump([r["production"] for r in result["frames"]], f, allow_nan=False)
            for group in [entry["clip"]] + ([] if entry["condition"]=="repeat"
                                             else [entry["condition"], "pooled"]):
                groups[key,group].append((ref,result))
            print(name, flush=True)
    for key in keys:
        report = {}
        for (model,group), pairs in groups.items():
            if model != key:
                continue
            before, after = zip(*pairs)
            old = stats(before)
            if any(original[group][key][k]!=v for k,v in old.items()):
                raise ValueError("Reference mismatch "+group)
            new = stats(after)
            traces = [r["production"]["trace"] for clip in after for r in clip["frames"]]
            report[group] = dict(before=old, after=new,
                restarts=Counter(t["promotion"]["restart"] for t in traces
                                 if t.get("promotion",{}).get("restart")),
                guard=Counter(t["guard"]["restart"] for t in traces
                              if t.get("guard",{}).get("restart")))
        with (dest/(key+"_summary.json")).open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(key, report["pooled"]["after"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--models",nargs="+",choices=KEYS,default=KEYS)
    parser.add_argument("--er6",action="store_true",help="Replay the complete ER candidate")
    args = parser.parse_args()
    evaluate(args.dest, args.models, er6=args.er6)
