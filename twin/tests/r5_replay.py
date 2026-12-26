"""Replay ordered masks without sharing state across clips or settings."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine


def metrics(records):
    pairs = list(zip(records, records[1:]))
    active = [(a,b) for a,b in pairs if a["lane_center_x"] is not None and b["lane_center_x"] is not None]
    def signed(r):
        if "offset_normalized" in r:
            return r["offset_normalized"]
        # Pre-HC3 archived captures used 187.5 nominal cm per half width.
        return np.sign(r["lane_center_x"]-320)*r["offset_cm"] / 187.5
    steps = [abs(signed(a)-signed(b)) for a,b in active]
    runs = []
    gap = 0
    for r in records:
        if r["lane_center_x"] is None:
            gap += 1
        elif gap:
            runs.append(gap)
            gap = 0
    return dict(frames=len(records), targets=sum(r["lane_center_x"] is not None for r in records),
                modes=Counter(r["mode"] for r in records),
                transitions=sum(a["mode"]!=b["mode"] for a,b in pairs),
                active_pairs=len(active),
                reversals=sum({a["direction"],b["direction"]}=={"LEFT","RIGHT"} for a,b in active),
                peak_step_normalized=max(steps,default=None),
                p95_step_normalized=float(np.percentile(steps,95)) if steps else None,
                longest_gap=max(runs+[gap]), recovered_gaps=len(runs),
                median_recovery_frames=float(np.median(runs)) if runs else None,
                widths=Counter(r.get("width_source") for r in records if r["mode"]=="LANE_GUIDANCE"))


def run(cache, dest):
    metadata = sorted(cache.glob("*/meta.json"))
    if not metadata:
        raise ValueError(f"No captured clips in {cache}")
    dest.mkdir(exist_ok=False)
    report = {}
    clips = {}
    with (dest/"frames.csv").open("x",newline="") as f:
        writer = None
        for meta in metadata:
            info = json.loads(meta.read_text())
            assert len(info["baseline"]) == info["count"] > 0 and info["fps"] > 0
            models = clips.setdefault((info["sha256"], info["count"], info["fps"]), set())
            assert info["model"] not in models
            models.add(info["model"])
            engines = [TrajectoryEngine(ema_alpha=.4) for _ in range(2)]
            runs = [[],[]]
            for i in range(info["count"]):
                with np.load(meta.parent/f"{i}.npz") as z:
                    road,ego,_ = np.unpackbits(z["masks"],axis=-1)
                    prob = np.zeros(road.shape,np.float32)
                    prob.ravel()[z["idx"]] = z["prob"]
                for enabled,engine in enumerate(engines):
                    d = engine.process_frame(road,prob>.5,ego&road if enabled else None,prob)
                    r = dict(model=info["model"],clip=info["name"],frame=i,ego=enabled)
                    for k in ("mode","direction","offset_cm","lane_center_x","ref_y","width_source",
                              "width_ratio","lane_rejection","guidance_rejection","offset_px","offset_normalized",
                              "offset_source","measurement_width_px","offset_unavailable_reason"):
                        r[k]=d[k]
                    if r["lane_center_x"] is not None:
                        y,x=round(r["ref_y"]),round(r["lane_center_x"])
                        assert road[y,x]
                        if r["mode"]=="EGO_LANE_FALLBACK":
                            assert enabled and ego[y,x]
                        assert abs(r["offset_normalized"]) <= (.75 if r["mode"]=="LANE_GUIDANCE" else 1.5)
                        if r["offset_cm"] is not None:
                            assert r["mode"]=="LANE_GUIDANCE" and np.isclose(
                                r["offset_cm"], abs(r["offset_px"]) * 375 / r["measurement_width_px"])
                        else:
                            if r["offset_unavailable_reason"] == "unmeasurable_prior_pair":
                                assert r["width_source"] == "recent_pair"
                            else:
                                assert r["offset_unavailable_reason"] in ("unstable_pair","region_edges","region_centroid")
                    else:
                        assert r["direction"]=="UNKNOWN" and r["offset_cm"] is None and r["offset_px"] is None
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(r))
                        writer.writeheader()
                    writer.writerow(r)
                    runs[enabled].append(r)
            for enabled in (0,1):
                key=meta.parent.name+("_on" if enabled else "_off")
                old = metrics([frame[enabled] for frame in info["baseline"]])
                new = metrics(runs[enabled])
                report[key]=dict(sha256=info["sha256"],fps=info["fps"],before=old,after=new)
                print(key, new["targets"], new["transitions"], new["reversals"],new["widths"],flush=True)
    with (dest/"summary.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    assert all(models == {"A", "LF2"} for models in clips.values()), clips
    assert all(v["after"]["reversals"] == 0 for v in report.values()), "Direct reversal detected"


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
