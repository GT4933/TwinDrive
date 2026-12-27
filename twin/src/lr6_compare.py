"""Rebuild matched three-checkpoint TR summaries from production decisions."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

from twin.src.lr6_video import ROOT, EXPECTED, BASE, catalog
from twin.src.evaluate_temporal import validate_pair
from twin.src.evaluate_tr import stats
from twin.src.utils.temporal_metrics import compare
from twin.src.utils.tr_review import spans

TR = Path("outputs/tr/paired")
KEYS = ("A","LF2","LR5")


def load(path):
    return json.loads(path.read_bytes())


def trio(entry):
    stem = Path(entry["clip"]).stem
    files = [key+"_"+stem+".json" for key in KEYS[:2]]
    references = [load(BASE/entry["capture"]/name) for name in files]
    validate_pair(entry,references)
    for ref,name in zip(references,files):
        for r,d in zip(ref["frames"],load(TR/name),strict=True):
            r["production"] = d
    candidate = load(ROOT/"video"/(stem+".json"))
    if (candidate["checkpoint"]!=EXPECTED or candidate["model"]!="LR5" or
            any(candidate[k]!=references[0][k] for k in ("clip","sha256","fps","size","alpha","thresholds"))):
        raise ValueError("Clip identity "+stem)
    for i,(r,c) in enumerate(zip(references[0]["frames"],candidate["frames"],strict=True)):
        if c["frame"]!=i or r["gray_sha256"]!=c["gray_sha256"]:
            raise ValueError("Frame order "+stem)
        d = c["production"]
        active = d["mode"] in ("LANE_GUIDANCE","EGO_LANE_FALLBACK","UNMARKED_CORRIDOR_FALLBACK")
        if any((d[k] is not None)!=active for k in ("x","y","offset")) or active!=(d["direction"]!="UNKNOWN"):
            raise ValueError("Stale or incomplete telemetry")
    return dict(zip(KEYS,[*references,candidate]))


def report(group):
    pairs = {a+"_"+b:compare([(g[a],g[b]) for g in group]) for a,b in combinations(KEYS,2)}
    result = dict(pairs=pairs)
    for k in KEYS:
        clips = [g[k] for g in group]
        m = stats(clips)
        waits = [(j-i+1,c["clip"],i,j) for c in clips for i,j in spans(
            row["production"]["veto"]=="pending_transition" for row in c["frames"])]
        m["longest_pending"] = max(waits,default=(0,None,None,None))
        result[k] = m
    return result


def main():
    groups = defaultdict(list)
    entries = catalog()
    if len({e["clip"] for e in entries})!=22 or len(entries)!=22:
        raise ValueError("Incomplete catalog")
    for e in entries:
        item = trio(e)
        groups[e["clip"]].append(item)
        if e["condition"]!="repeat":
            groups[e["condition"]].append(item)
            groups["pooled"].append(item)
    results = {k:report(g) for k,g in groups.items()}
    baseline = load(TR/"summary.json")["pooled"]["tr"]
    for k in KEYS[:2]:
        if any(results["pooled"][k][metric]!=value for metric,value in baseline[k].items()):
            raise ValueError("TR baseline changed "+k)
    if len(groups["pooled"])!=21 or results["pooled"]["LR5"]["frames"]!=6245:
        raise ValueError("Pooled population changed")
    with (ROOT/"temporal.json").open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
    print("Direct reversals",sum(results[e["clip"]]["LR5"]["direct_reversals"] for e in entries))


if __name__=="__main__":
    main()
