"""Check LR reports against frozen LF5 tables and L4 derivatives for A and LF2."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


def check(folder, key):
    root = folder/key
    baseline = Path("outputs/lf5_lane_diagnostics"+("" if key=="A" else "_lf2_seed42"))
    audit = json.loads(Path(f"outputs/l4_l5/{key}.json").read_bytes())
    report = json.loads((root/"summary.json").read_bytes())
    lr = report["lr"]
    if (report["checkpoint_sha256"]!=audit["meta"]["sha256"] or
            lr["checkpoint"]["run_id"]!=audit["meta"]["run_id"] or
            lr["target"]!="g3_lane_v1" or report["threshold"]!=.5):
        raise ValueError("Checkpoint or target mismatch")
    for name in ("frames.csv","thresholds.csv","paths.csv","losses.csv"):
        data = (root/name).read_bytes()
        if sha256(data).hexdigest()!=report["csv_sha256"][name]:
            raise ValueError(f"Corrupt report {name}")
        if name!="losses.csv" and data!=(baseline/name).read_bytes():
            raise ValueError(f"LF5 results changed for {key} {name}")
    with (root/"losses.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["name"] for r in rows]!=list(audit["frames"]) or len(rows)!=454:
        raise ValueError("Unexpected LR rows")
    comparisons = 0
    for r in rows:
        old = audit["frames"][r["name"]]
        for field in r.keys()-{"density","name"}:
            original = field.replace("pixel","focal").replace("overlap","tv90")
            if not math.isclose(float(r[field]),old[original],abs_tol=1e-6,rel_tol=1e-5):
                raise ValueError(f"Changed {key} {r['name']} {field}")
            comparisons += 1
    if {k:v["images"] for k,v in lr["density"].items()}!={"empty":15,"sparse":99,"regular":340}:
        raise ValueError("Wrong LF2 density cohorts")
    for k in ("tp","fp","fn","tn"):
        if sum(v[k] for v in lr["density"].values())!=report[lr["target"]][k]:
            raise ValueError("Unreconciled confusion counts")
    for field in ("paths","measurable","unsupported_2px","fragmented_2px","length_px","covered_2px"):
        if not math.isclose(sum(v[field] for v in lr["marking"].values()),report["paths"][field]):
            raise ValueError(f"Unreconciled path total {field}")
    print(key, len(rows), "images,", comparisons, "numerical comparisons passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    for key in ("A","LF2"):
        check(args.folder,key)
