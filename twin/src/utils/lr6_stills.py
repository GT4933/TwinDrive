"""LR6 paired validation checks and lane sampling intervals. Run after LR5 image parity."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/lr6")


def load(path):
    return json.loads(path.read_bytes())


def intervals(models):
    names = sorted(models["LR5"])
    groups, indices = np.unique([n.split("-")[0] for n in names],return_inverse=True)
    sample = np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    estimates = {}
    for k,rows in models.items():
        counts = np.array([[int(rows[n][f]) for f in ("tp","fp","fn")] for n in names])
        totals = np.zeros((len(groups),3))
        np.add.at(totals,indices,counts)
        tp,fp,fn = totals[sample].sum(1).T
        estimates[k] = dict(iou=tp/(tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn))
    return dict(groups=len(groups),delta_pp={
        k:{m:np.percentile(100*(estimates["LR5"][m]-values),[2.5,97.5]).tolist()
           for m,values in estimates[k].items()} for k in ("A","LF2")})


def guidance(rows, names):
    active = [rows[n] for n in names if rows[n].get("x") is not None]
    ego = [r for r in active if r["mode"]=="EGO_LANE_FALLBACK"]
    return dict(modes=dict(Counter(rows[n]["mode"] for n in names)),
                targets=len(active), outside_road=sum(r["road_hit"]==0 for r in active),
                void=sum(r["road_hit"] in (None,255) for r in active),
                outside_ego=sum(r["ego_hit"]==0 for r in active),
                fallback_outside_ego=sum(r["ego_hit"]==0 for r in ego))


def main():
    candidate = load(ROOT/"parity.json")
    prior = load(Path("outputs/v2/primary.json"))
    report = load(ROOT/"LR5.json")
    if (prior["manifest"]!=report["g3_manifest_sha256"] or prior["threshold"]!=.5
            or prior["lanes"]!=report["lanes"]["g3_lane_v1"]["manifest_sha256"]
            or candidate["checkpoint"]!=report["checkpoint"]["sha256"]):
        raise ValueError("Inconsistent input")
    names = set(candidate["frames"])
    bdd = {n for n in names if n.startswith("bdd100k_")}
    if len(names)!=658 or len(bdd)!=454:
        raise ValueError("Unexpected populations")
    frames,paths,summary = {},{},{}
    for k in ("A","LF2","LR5"):
        root = (ROOT if k=="LR5" else Path("outputs/lr"))/k
        raw = candidate if k=="LR5" else prior["results"][k]
        checkpoint = candidate["checkpoint"] if k=="LR5" else raw["checkpoint"]["sha256"]
        data = load(root/"summary.json")
        if raw["frames"].keys()!=names or data["checkpoint_sha256"]!=checkpoint:
            raise ValueError("Mismatched inputs")
        for file,digest in data["csv_sha256"].items():
            if sha256((root/file).read_bytes()).hexdigest()!=digest:
                raise ValueError(file)
        with (root/"frames.csv").open(newline="") as f:
            frames[k] = {r["name"]:r for r in csv.DictReader(f) if r["version"]=="g3_lane_v1"}
        with (root/"paths.csv").open(newline="") as f:
            paths[k] = {(r["name"],r["object_id"]):r for r in csv.DictReader(f)}
        if frames[k].keys()!=bdd or len(paths[k])!=3541 or paths[k].keys()!=paths["A"].keys():
            raise ValueError("Unpaired images or paths")
        for n,row in frames[k].items():
            if row["target_pixels"]!=frames["A"][n]["target_pixels"]:
                raise ValueError(n)
        if k=="LR5":
            for version,metrics in report["lanes"].items():
                for field in ("tp","fp","fn","tn","f1_2px","f1_5px"):
                    if data[version][field]!=metrics[field]:
                        raise ValueError("LR evaluation mismatch")
        summary[k] = dict(bdd=guidance(raw["frames"],bdd),idd=guidance(raw["frames"],names-bdd))
    for k in ("A","LF2"):
        hits = Counter()
        for n,r in paths["LR5"].items():
            old = paths[k][n]
            if any(r[x]!=old[x] for x in ("category","length_px","style","direction")):
                raise ValueError(n)
            hits[bool(float(old["covered_2px"])),bool(float(r["covered_2px"]))] += 1
        summary[k].update(recovered=hits[False,True],lost=hits[True,False])
    for k in frames:
        raw = candidate if k=="LR5" else prior["results"][k]
        empty = {n for n,r in frames[k].items() if int(r["target_pixels"])==0}
        summary[k]["empty_lane_modes"] = dict(Counter(raw["frames"][n]["mode"] for n in empty))
        summary[k]["empty_ego_fallback"] = sum(
            raw["frames"][n]["mode"]=="EGO_LANE_FALLBACK" and candidate["frames"][n]["empty_ego"]
            for n in bdd)
        summary[k]["conditions"] = {}
        for field in ("timeofday","weather","scene"):
            grouped = {}
            for label in sorted({r[field] for r in frames[k].values()}):
                subset = [r for r in frames[k].values() if r[field]==label]
                tp,fp,fn = [sum(int(r[q]) for r in subset) for q in ("tp","fp","fn")]
                grouped[label] = dict(images=len(subset),iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                                      recall=tp/(tp+fn) if tp+fn else None)
            summary[k]["conditions"][field] = grouped
    summary["LR5"]["without_ego"] = dict(Counter(r["without_ego"] for r in candidate["frames"].values()))
    summary["intervals"] = intervals(frames)
    with (ROOT/"stills.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(summary)


if __name__=="__main__":
    main()
