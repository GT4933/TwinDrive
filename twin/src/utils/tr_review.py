"""Compare V3 and TR per-frame events, including long disagreement runs."""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path


def spans(flags):
    start = 0
    for flag, items in groupby(flags):
        end = start + sum(1 for _ in items)
        if flag:
            yield (start,end-1)
        start = end


def opposed(a,b):
    return {a["direction"],b["direction"]} == {"LEFT","RIGHT"}


def review(old, new):
    if len(old)!=len(new):
        raise ValueError("Unpaired temporal data")
    lost = [x["offset"] is not None and y["offset"] is None for x,y in zip(old,new)]
    gained = [x["offset"] is None and y["offset"] is not None for x,y in zip(old,new)]
    out = dict(lost=sum(lost),gained=sum(gained),changed_side=sum(map(opposed,old,new)))
    for label, rows in (("v3",old),("tr",new)):
        active = [d["offset"] is not None for d in rows]
        fallback = ["FALLBACK" in d["mode"] for d in rows]
        changes = sum(active[i] and active[i-1] and rows[i]["mode"]!=rows[i-1]["mode"]
                      for i in range(1,len(rows)))
        pending = [d["veto"]=="pending_transition" for d in rows]
        out[label] = dict(active=sum(active),fallback=sum(fallback),source_changes=changes,
                          longest_pending=max((b-a+1 for a,b in spans(pending)),default=0),
                          longest_fallback=max((b-a+1 for a,b in spans(fallback)),default=0))
    return out


def inspect(folder):
    with open("docs/g3_v3_clips.csv",newline="") as f:
        catalog = list(csv.DictReader(f))
    results = {}
    for e in catalog:
        stem = Path(e["clip"]).stem
        pair = []
        result = dict(condition=e["condition"])
        for model in ("A","LF2"):
            filename = f"{model}_{stem}.json"
            ref = json.loads((Path("outputs/v3")/e["capture"]/filename).read_bytes())
            old = [row["production"] for row in ref["frames"]]
            new = json.loads((folder/filename).read_bytes())
            result[model] = review(old,new)
            pair.append((old,new))
        for label,(a,b) in zip(("v3","tr"),zip(*pair)):
            result[label+"_opposition"] = [
                dict(first=i,last=j,frames=j-i+1,ms=1000*(j-i+1)/float(e["fps"]))
                for i,j in spans(map(opposed,a,b))]
        results[stem] = result
    with (folder/"review.json").open("x") as out:
        json.dump(results,out,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    inspect(parser.parse_args().folder)
