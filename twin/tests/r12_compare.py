"""Compare paired G7 and R1/R2 reports. Pass baseline and current directories."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def stills(rows, prefix):
    active = [r for r in rows if r[prefix+"_x"]]
    return dict(targets=len(active), hits=sum(r[prefix+"_hit"]=="1" for r in active),
                empty=sum(r["empty"]=="1" for r in active),
                outside_road=sum(r[prefix+"_road_hit"]=="0" for r in active),
                vetoes=Counter(r[prefix+"_veto"] for r in rows if r.get(prefix+"_veto")))


def motion(rows):
    pairs = [(a,b) for a,b in zip(rows, rows[1:]) if a["name"]==b["name"]]
    assert len(rows)==304 and len(pairs)==266
    active = [(a,b) for a,b in pairs if a["ema"] and b["ema"]]
    jumps = [abs(float(a["ema"])-float(b["ema"])) for a,b in active]
    return dict(switches=sum(a["mode"]!=b["mode"] for a,b in pairs),
                active_pairs=len(active), largest_step_cm=max(jumps),
                direct_reversals=sum({a["ema_direction"], b["ema_direction"]}=={"LEFT","RIGHT"}
                                     for a,b in active),
                targets=sum(bool(r["ema"]) for r in rows),
                hits=sum(r["ema_hit"]=="1" for r in rows),
                withheld=Counter(r["rejection"] for r in rows if r.get("rejection")))


def compare(before, after):
    reports = {}
    frames = [read(root, "frames.csv") for root in (before, after)]
    jitter = [read(root, "jitter.csv") for root in (before, after)]
    for tables, keys, count in [(frames, ("model","lane","name"), 1974),
                                (jitter, ("model","name","ego","step","dx"), 1216)]:
        assert len(tables[0])==len(tables[1])==count
        for old, new in zip(*tables):
            assert all(old[k]==new[k] for k in keys)
    for model, lane in [("A","50"), ("LF2","50"), ("LF2","35")]:
        report = reports[model+lane] = {}
        for setting in ("on","off"):
            summary = []
            for table in frames:
                selected = [r for r in table if r["model"]==model and r["lane"]==lane and r["domain"]=="bdd"]
                assert len(selected)==454
                summary.append(stills(selected, setting))
            report[setting] = summary
        if lane=="50":
            assert report["on"][1]["empty"] < report["on"][0]["empty"]
            for ego in ("1","0"):
                pair = [motion([r for r in t if r["model"]==model and r["ego"]==ego]) for t in jitter]
                assert pair[1]["direct_reversals"]==0
                assert pair[1]["largest_step_cm"] < pair[0]["largest_step_cm"]
                report["sequence_ego_"+ego] = pair
    with (after / "comparison.json").open("x") as f:
        json.dump(reports, f, indent=2, allow_nan=False)


if __name__=="__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
