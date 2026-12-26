"""Aggregate matched G7 decisions and grouped uncertainty without model updates."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def bootstrap(rows, first, second):
    # Paired change in hits per 454 frames. Resample complete BDD groups.
    groups = {}
    for a, b in zip(first, second):
        assert a["name"] == b["name"]
        key = a["group"]
        totals = groups.setdefault(key, [0, 0])
        totals[0] += int(a[rows[0]] == "1") - int(b[rows[1]] == "1")
        totals[1] += 1
    rng = np.random.default_rng(42)
    draws = np.array(list(groups.values()))[rng.integers(len(groups), size=(5000, len(groups)))].sum(axis=1)
    return np.round(np.percentile(100 * draws[:,0] / draws[:,1], [2.5,97.5]), 2).tolist()


def summary(rows, key):
    targets = [r for r in rows if r[key+"_x"]]
    return dict(targets=len(targets), hits=sum(r[key+"_hit"]=="1" for r in targets),
                empty=sum(r["empty"]=="1" for r in targets),
                outside_road=sum(r[key+"_road_hit"]=="0" for r in targets),
                void=sum(not r[key+"_road_hit"] for r in targets),
                modes=Counter(r[key+"_mode"] for r in rows),
                hits_by_mode=Counter(r[key+"_mode"] for r in targets if r[key+"_hit"]=="1"),
                empty_by_mode=Counter(r[key+"_mode"] for r in targets if r["empty"]=="1"))


def jitter(rows):
    pairs = [(a,b) for a,b in zip(rows, rows[1:]) if a["name"]==b["name"]]
    continuous = [(a,b) for a,b in pairs if a["mode"]==b["mode"] and a["raw"]]
    report = dict(pairs=len(pairs), switches=sum(a["mode"]!=b["mode"] for a,b in pairs),
                  scenes_with_switches=len({a["name"] for a,b in pairs if a["mode"]!=b["mode"]}),
                  continuous=len(continuous))
    for p in ("raw","ema"):
        change = [abs(float(a[p])-float(b[p])) for a,b in continuous]
        report[p] = dict(mean_step_cm=round(float(np.mean(change)),2),
                         direction_changes=sum(a[p+"_direction"]!=b[p+"_direction"] for a,b in continuous),
                         hits=sum(r[p+"_hit"]=="1" for r in rows))
    return report


def run(root):
    with (root / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    with (root / "jitter.csv").open() as f:
        shifts = list(csv.DictReader(f))
    assert len(frames)==1974 and len(shifts)==1216
    output, bdd = {}, {}
    for model, lane in [("A","50"), ("LF2","50"), ("LF2","35")]:
        tag = model+lane
        rows = [r for r in frames if r["model"] == model and r["lane"] == lane]
        b = bdd[tag] = [r for r in rows if r["domain"]=="bdd"]
        idd = [r for r in rows if r["domain"]=="idd"]
        assert len(b)==454 and len(idd)==204 and len(set(r["name"] for r in rows))==658
        report = output[tag] = dict(bdd={p:summary(b,p) for p in ("old","old_off","on","off","wide","strict")},
                                    idd={p:summary(idd,p) for p in ("on","off")})
        report["rejections"] = Counter(r["on_reason"] or "accepted" for r in b)
        report["offset"] = {p:summary([r for r in b if r["on_reason"]=="offset_limit"],p)
                            for p in ("old","on","off")}
        report["ci_pp"] = {a+"-"+z:bootstrap((a+"_hit", z+"_hit"), b, b)
                           for a,z in [("on","old"), ("off","old_off"), ("on","off")]}
        if lane=="50":
            report["jitter"] = {e:jitter([r for r in shifts if r["model"]==model and r["ego"]==e])
                                for e in ("0","1")}
    output["A_minus_LF2_pp_ci"] = bootstrap(("on_hit","on_hit"), bdd["A50"], bdd["LF250"])
    output["A_minus_LF2_experimental_pp_ci"] = bootstrap(("on_hit","on_hit"), bdd["A50"], bdd["LF235"])
    with (root / "summary.json").open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
