"""Cross-check H1–H5 tables against the original A HUD and ER6 pooled counts."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys


DETAILS = {"weak_local_support":"Weak target support","unanchored_branch":"No connected near corridor",
           "separating_marking":"Marking separates target","conflicting_branch":"Conflicting corridor evidence",
           "truncated_branch":"Short off-axis corridor"}


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def review(root):
    archive = {r["image"]:r for r in rows(Path("outputs/h45/final/hud.csv")) if r["model"]=="A"}
    if len(archive)!=658:
        raise ValueError("Incomplete archived HUD")
    result = {}
    for model in ("A","LR5"):
        er6 = json.loads(Path(f"outputs/er6/final_video/{model}_summary.json").read_bytes())
        for policy in ("tr","er"):
            for kind in ("stills","video","ego_off"):
                group = f"{kind}_{model}_{policy}"
                directory = root/group
                counts = json.loads((directory/"summary.json").read_bytes())
                reasons,pooled,seen = Counter(),Counter(),set()
                for row in rows(directory/"checks.csv"):
                    identity = row["name"],row["frame"],row["profile"]
                    if identity in seen or row["calibration_status"]!="uncalibrated":
                        raise ValueError(identity)
                    seen.add(identity)
                    reason = row["guidance_rejection"]
                    if reason in DETAILS:
                        if row["guidance_detail"]!=DETAILS[reason] or row["offset_status"]!="unavailable":
                            raise ValueError(identity)
                        if row["profile"]=="default":
                            reasons[reason]+=1
                    if kind=="video" and row["name"]!="challenge.mp4":
                        pooled[row["profile"]+"_"+row["offset_status"]]+=1
                    if group=="stills_A_tr" and row["profile"]=="default":
                        for k,v in archive[row["name"]].items():
                            if k in ("model","image") or row[k]==v:
                                continue
                            if k not in ("offset_px","offset_cm") or not math.isclose(
                                    float(v),float(row[k]),abs_tol=1e-8):
                                raise ValueError((identity,k,v,row[k]))
                if len(seen)!=sum(p.get("total",0) for p in counts.values()):
                    raise ValueError(group)
                if kind=="video":
                    target = er6["pooled"]["after" if policy=="er" else "before"]["targets"]
                    for profile in ("default","alternate"):
                        if (pooled[profile+"_estimated"]+pooled[profile+"_pixel_only"]!=target or
                                pooled[profile+"_unavailable"]!=6245-target):
                            raise ValueError(group)
                if kind=="stills" and policy=="er" and set(reasons)!=set(DETAILS):
                    raise ValueError("Missing ER rejection class")
                result[group] = dict(counts=counts,er_reasons=reasons,pooled=pooled)
    with (root/"review.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    review(Path(sys.argv[1]))
