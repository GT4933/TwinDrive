"""V2. Aggregate matched A and LF2 predictions by condition from the project root."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from twin.src.utils.split_data import SIZE
from twin.src.utils.v1_audit import MANIFEST, manifest

KEYS = ("A", "LF2")
MODES = ("LANE_GUIDANCE", "EGO_LANE_FALLBACK", "UNMARKED_CORRIDOR_FALLBACK",
         "DRIVABLE_AREA_ONLY", "NO_DETECTION")


def ratio(a, b):
    return a / b if b else None


def summarize(rows, domain):
    result = {}
    for task in (("road","lane","ego") if domain == "bdd" else ("road",)):
        counts = Counter()
        for r in rows:
            counts.update(r[task])
        tp, fp, fn, tn = [counts[k] for k in ("tp","fp","fn","tn")]
        iou = ratio(tp, tp+fp+fn)
        bg = ratio(tn, tn+fp+fn)
        values = dict(counts, iou=iou, miou=(iou+bg)/2 if None not in (iou,bg) else None,
                      precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn),
                      pixel_accuracy=ratio(tp+tn,tp+tn+fp+fn))
        result.update({task+"_"+k:v for k,v in values.items()})
    if domain != "semantic":
        modes = Counter(r["mode"] for r in rows)
        targets = sum(r["target"] for r in rows)
        if sum(modes[m] for m in MODES[:3]) != targets or set(modes)-set(MODES):
            raise ValueError("Inconsistent guidance modes")
        result.update({m:modes[m] for m in MODES})
        result.update(targets=targets, coverage=targets/len(rows),
                      fallback=modes[MODES[1]]+modes[MODES[2]],
                      outside_road=sum(r["road_hit"] is False for r in rows),
                      void_targets=sum(r["target"] and r["road_hit"] is None for r in rows))
        result["road_hit_rate"] = ratio(targets-result["void_targets"]-result["outside_road"],
                                        targets-result["void_targets"])
        if domain == "bdd":
            hits = sum(r["ego_hit"] is True for r in rows)
            empty = [r for r in rows if r["ego"]["tp"]+r["ego"]["fn"] == 0]
            result.update(ego_hits=hits, ego_misses=targets-hits, ego_hit_rate=ratio(hits,targets),
                          hits_per_frame=hits/len(rows), empty_ego=len(empty),
                          targets_on_empty=sum(r["target"] for r in empty))
    return result


def verify_primary(key, rows, conditions, checkpoint):
    path = "experiment_A" if key == "A" else "lf2_seed42"
    report = Path("outputs/lr6/LR5.json") if key=="LR5" else Path(f"outputs/lf6_lane_evaluation/{path}.json")
    ref = json.loads(report.read_bytes())
    if checkpoint != ref["checkpoint"]:
        raise ValueError(f"Checkpoint identity mismatch for {key}")
    for domain in ("bdd","idd"):
        totals = summarize([v for n,v in rows.items() if conditions[n]["domain"]==domain], domain)
        for metric, expected in ref["shared"].items():
            if metric.startswith(domain+"_"):
                field = metric.removeprefix(domain+"_").replace("da_", "road_")
                if not math.isclose(totals[field], expected, abs_tol=1e-7):
                    raise ValueError(f"{key} disagrees with LF6 for {metric}")
        if domain=="bdd":
            for k in ("tp","tn","fp","fn"):
                if totals["lane_"+k] != ref["lanes"]["g3_lane_v1"][k]:
                    raise ValueError("LF2 lane counts changed")
    if key=="LR5":
        reference = json.loads(Path("outputs/lr6/parity.json").read_bytes())
        if reference["checkpoint"]!=checkpoint["sha256"] or reference["frames"].keys()!=rows.keys():
            raise ValueError("LR5 parity reference mismatch")
        for name,r in rows.items():
            d = reference["frames"][name]
            if d["mode"]!=r["mode"] or (r["target"] and (round(d["x"]),round(d["y"]))!=(r["x"],r["y"])):
                raise ValueError("LR5 guidance mismatch "+name)
        return
    with Path("outputs/r345/frames.csv").open(newline="") as f:
        previous = [r for r in csv.DictReader(f) if r["model"]==key and r["lane"]=="50"]
    if len(previous)!=len(rows) or {r["name"] for r in previous}!=rows.keys():
        raise ValueError("Guidance population mismatch")
    for old in previous:
        r = rows[old["name"]]
        if old["on_mode"] != r["mode"]:
            raise ValueError(f"Guidance mode mismatch on {old['name']}")
        for field,alias in (("ego_hit","on_hit"),("road_hit","on_road_hit")):
            if old[alias] != ("" if r[field] is None else str(int(r[field]))):
                raise ValueError(f"Guidance mismatch on {old['name']}")


def inputs(root, semantic, keys=KEYS):
    conditions = json.loads((root/"conditions.json").read_bytes())["frames"]
    primary = json.loads((root/"primary.json").read_bytes())
    v1 = json.loads(semantic.read_bytes())
    names = {r["name"]:r["domain"] for r in manifest() if r["split"]!="train"}
    if names != {n:r["domain"] for n,r in conditions.items()} or primary["manifest"] != MANIFEST or (
            v1["manifest_sha256"] != MANIFEST or v1["decision"]!="sigmoid > 0.5" or primary["threshold"]!=.5
            or primary["precision"]!="FP32" or v1["precision"]!="FP32"):
        raise ValueError("Split or evaluation settings changed")
    sem_names = {k for k,v in names.items() if v=="semantic"}
    models = {}
    for key in keys:
        model = primary["results"][key]
        rows = model["frames"]
        sem = v1["results"][key]
        if rows.keys()!=names.keys()-sem_names or sem["frames"].keys()!=sem_names or (
                sem["checkpoint"]["sha256"] != model["checkpoint"]["sha256"]):
            raise ValueError("V1/V2 checkpoint or membership mismatch")
        verify_primary(key, rows, conditions, model["checkpoint"])
        if any(sum(r[k] for r in sem["frames"].values()) != v for k,v in sem["counts"].items()):
            raise ValueError("V1 totals changed")
        rows.update({n:dict(road=v) for n,v in sem["frames"].items()})
        for name,row in rows.items():
            c, t = conditions[name], row["road"]
            if (sum(t.values())!=SIZE[0]*SIZE[1] or t["tp"]+t["fn"]!=c["positive"]
                    or t["void"]!=SIZE[0]*SIZE[1]-c["valid"]):
                raise ValueError(f"Pixel coverage changed for {name}")
        models[key] = rows
    for n,c in conditions.items():
        if c["domain"]=="bdd":
            for task in ("ego","lane"):
                positives = {m[n][task]["tp"]+m[n][task]["fn"] for m in models.values()}
                if len(positives)!=1:
                    raise ValueError(f"Target changed for {n}")
                c["fields"][task+"_target"] = "present" if positives.pop() else "empty"
    return conditions, models


def aggregate(conditions, models, keys=KEYS):
    buckets = defaultdict(list)
    schema = {}
    for n,c in conditions.items():
        if c["fields"].keys() != schema.setdefault(c["domain"], set(c["fields"])):
            raise ValueError(f"Incomplete condition fields for {n}")
        for field,value in c["fields"].items():
            buckets[c["domain"],field,value].append(n)
    for (domain,field,value),names in sorted(buckets.items()):
        groups = len({conditions[n]["group"] for n in names})
        row = dict(domain=domain, condition=field, value=value, images=len(names), groups=groups,
                   small=len(names)<30 or groups<10)
        for key in keys:
            scores = summarize([models[key][n] for n in names], domain)
            row.update({key+"_"+k:v for k,v in scores.items()})
        for k in ("road_iou","lane_iou","ego_iou","coverage","ego_hit_rate","hits_per_frame"):
            a,b = (row.get(model+"_"+k) for model in keys)
            if a is not None and b is not None:
                row["delta_pp_"+k] = 100*(b-a)
        yield row


def verify_partitions(rows):
    """Every condition axis partitions its domain, including undefined metadata."""
    totals = {r["domain"]:r for r in rows if r["condition"]=="all"}
    parts = defaultdict(Counter)
    for row in rows:
        part = parts[row["domain"],row["condition"]]
        part.update({k:v for k,v in row.items() if type(v) is int and k!="groups"})
    for (domain,field), counts in parts.items():
        if any(totals[domain][k] != v for k,v in counts.items()):
            raise ValueError(f"Condition counts do not reconcile for {domain} {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--semantic", type=Path, default=Path("outputs/v1/results.json"))
    args = parser.parse_args()
    conditions,models = inputs(args.folder,args.semantic)
    rows = list(aggregate(conditions,models))
    verify_partitions(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    out = args.folder/"conditions.csv"
    with out.open("x",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(out,Counter(r["domain"] for r in rows), "SHA-256",sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

