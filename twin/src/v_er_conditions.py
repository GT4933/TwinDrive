"""V1/V2 A vs LR5 with default and complete ER decisions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from twin.src.evaluate_conditions import aggregate, inputs, verify_partitions
from twin.src.utils.semantic_evaluation import paired


KEYS = ("A","LR5")


def load(path):
    return json.loads(path.read_bytes())


def checked_policy(frame, saved):
    before,after = saved["tr"],saved["er"]
    if before["mode"]!=frame["mode"] or (before["x"] is not None)!=frame["target"]:
        raise ValueError("Inconsistent TR target")
    if frame["target"]:
        if (frame["x"],frame["y"])!=(round(before["x"]),round(before["y"])):
            raise ValueError("TR position changed")
        for field in ("ego_hit","road_hit"):
            if field in before and before[field]!=frame[field]:
                raise ValueError("TR label changed")
    if after["x"] is not None:
        if any(after[k]!=before[k] for k in ("x","y","mode","direction","offset")):
            raise ValueError("ER moved a target. Re-score from raw labels")
        if any(after[k]!=frame[k] for k in ("ego_hit","road_hit") if k in after):
            raise ValueError("ER label mismatch")
        return frame
    if after["direction"]!="UNKNOWN" or after["offset"] is not None or after["y"] is not None:
        raise ValueError("Stale ER telemetry")
    return dict(frame,mode=after["mode"],target=False,x=None,y=None,ego_hit=None,road_hit=None)


def run(folder):
    conditions,models = inputs(folder,folder/"semantic.json",KEYS)
    if load(folder/"conditions.json")!=load(Path("outputs/v2/conditions.json")):
        raise ValueError("Condition population changed")
    previous = load(Path("outputs/v1/results.json"))["results"]["A"]
    if previous["frames"]!=load(folder/"semantic.json")["results"]["A"]["frames"]:
        raise ValueError("A holdout counts changed")
    if load(folder/"primary.json")["results"]["A"]["frames"]!=load(Path("outputs/v2/primary.json"))["results"]["A"]["frames"]:
        raise ValueError("A validation changed")
    intervals = {}
    for domain,task in (("bdd","road"),("bdd","lane"),("bdd","ego"),("idd","road")):
        groups = {n:r["group"] for n,r in conditions.items() if r["domain"]==domain}
        a,b = [{n:models[k][n][task] for n in groups} for k in KEYS]
        interval = paired(a,b,groups)
        interval["iou_delta_pp"] = interval.pop("road_iou_delta_pp")
        intervals[domain+"_"+task] = interval
    updated = {}
    for key in KEYS:
        refs = load(Path("outputs/er6/final_stills")/(key+".json"))
        if refs.keys()!={n for n,c in conditions.items() if c["domain"]!="semantic"}:
            raise ValueError("ER population changed")
        updated[key] = {n:checked_policy(r,refs[n]) if n in refs else r for n,r in models[key].items()}
    tables = []
    for policy,predictions in (("tr",models),("er",updated)):
        rows = list(aggregate(conditions,predictions,KEYS))
        verify_partitions(rows)
        tables.append(rows)
        print(policy,Counter(row["domain"] for row in rows))
    export = []
    for row,other in zip(*tables,strict=True):
        if row["domain"]=="semantic":
            if row!=other:
                raise ValueError("Semantic regression")
            export.append(dict(policy="segmentation",**row))
        else:
            export.extend([dict(policy="tr",**row),dict(policy="er",**other)])
    with (folder/"conditions.csv").open("x",newline="",encoding="utf8") as f:
        out = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in export for k in r)))
        out.writeheader()
        out.writerows(export)
    with (folder/"paired.json").open("x") as f:
        json.dump(intervals,f,indent=2,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    run(parser.parse_args().folder)
