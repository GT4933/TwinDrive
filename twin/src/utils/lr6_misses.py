"""Review LR6 targets outside human BDD masks. Measure distance in 640 x 360 pixels."""
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .lr6_stills import ROOT, load


def misses(rows):
    for name,d in rows.items():
        if not name.startswith("bdd100k_") or d.get("x") is None:
            continue
        for kind,folder in (("road","masks_drivable"),("ego","masks_ego")):
            if d[kind+"_hit"]:
                continue
            path = Path("data/processed/g3/val")/folder/name
            mask = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            x,y = round(d["x"]),round(d["y"])
            if mask is None or mask.shape!=(360,640) or mask[y,x]>127:
                raise ValueError(path)
            ys,xs = np.nonzero(mask>127)
            distance = float(np.hypot(xs-x,ys-y).min()) if len(xs) else None
            yield dict(name=name,kind=kind,mode=d["mode"],x=x,y=y,distance_px=distance)


def main():
    prior = load(Path("outputs/v2/primary.json"))["results"]
    prior["LR5"] = load(ROOT/"parity.json")
    records = []
    for model,data in prior.items():
        rows = list(misses(data["frames"]))
        for kind in ("road","ego"):
            selected = [r for r in rows if r["kind"]==kind]
            ds = [r["distance_px"] for r in selected if r["distance_px"] is not None]
            print(model,kind,len(selected),Counter(r["mode"] for r in selected),
                  "empty",len(selected)-len(ds),"over5",sum(v>5 for v in ds),"over20",sum(v>20 for v in ds))
        records.extend(dict(model=model,**r) for r in rows)
    with (ROOT/"human_misses.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


if __name__=="__main__":
    main()
