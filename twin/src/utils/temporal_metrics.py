"""V3 sequence metrics. Gaps at the edges are censored, never joined across videos."""
from collections import Counter
from itertools import groupby, pairwise
import numpy as np


def quantile(values, p=95):
    return float(np.percentile(values,p)) if values else None


def opposite(a,b):
    return {a["direction"], b["direction"]} == {"LEFT","RIGHT"}


def episodes(rows, fps, key):
    start = 0
    for active, run in groupby(rows, lambda r:r[key]["offset"] is not None):
        length = sum(1 for _ in run)
        end = start+length
        if not active:
            kind = ("whole" if start==0 and end==len(rows) else "leading" if start==0 else
                    "trailing" if end==len(rows) else "internal")
            flip = kind=="internal" and opposite(rows[start-1][key], rows[end][key])
            yield dict(first=start,last=end-1,frames=length,ms=1000*length/fps,kind=kind,reversal=flip)
        start = end


def summarize(clips, key="production"):
    modes = Counter()
    counts = Counter()
    gaps, steps, same, matched, control, deviations = [], [], [], [], [], []
    mask_pairs = {name:[] for name in ("road","lane","ego")}
    seconds = 0.
    for clip in clips:
        rows = clip["frames"]
        fps = clip["fps"]
        seconds += len(rows)/fps
        counts["frames"] += len(rows)
        counts["pairs"] += len(rows)-1
        gaps.extend(episodes(rows,fps,key))
        for i,row in enumerate(rows):
            curr = row[key]
            modes[curr["mode"]] += 1
            counts["pending"] += curr["veto"]=="pending_transition"
            counts["targets"] += curr["offset"] is not None
            if not i:
                continue
            for name,values in mask_pairs.items():
                value = row[name+"_iou"]
                if value is not None:
                    values.append(value)
            prev = rows[i-1][key]
            if prev["mode"] != curr["mode"]:
                counts["changes"] += 1
                if i>=2 and rows[i-2][key]["mode"] == curr["mode"]:
                    counts["one_frame_switchbacks"] += 1
            if prev["offset"] is None or curr["offset"] is None:
                continue
            counts["direct_reversals"] += opposite(prev,curr)
            step = abs(prev["offset"]-curr["offset"])
            steps.append(step)
            if prev["mode"]==curr["mode"]:
                same.append(step)
                x,y = rows[i-1]["no_ema"],row["no_ema"]
                if x["mode"]==y["mode"]==curr["mode"]:
                    matched.append(step)
                    control.append(abs(x["offset"]-y["offset"]))
                    deviations.append(abs(y["offset"]-curr["offset"]))
    internal = [g["ms"] for g in gaps if g["kind"]=="internal"]
    targets = counts["targets"]
    fallback = modes["EGO_LANE_FALLBACK"]+modes["UNMARKED_CORRIDOR_FALLBACK"]
    return dict(frames=counts["frames"],seconds=seconds,targets=targets,coverage=targets/counts["frames"],
                modes=dict(modes),fallback=fallback,changes=counts["changes"],pairs=counts["pairs"],
                one_frame_switchbacks=counts["one_frame_switchbacks"],pending=counts["pending"],
                direct_reversals=counts["direct_reversals"],active_pairs=len(steps),
                p95_step=quantile(steps),peak_step=max(steps,default=None),same_mode_p95=quantile(same),
                matched_pairs=len(matched),matched_p95=quantile(matched),matched_no_ema_p95=quantile(control),
                matched_p95_deviation=quantile(deviations),gap_types=dict(Counter(g["kind"] for g in gaps)),
                gap_reversals=sum(g["reversal"] for g in gaps),recovered=len(internal),
                median_gap_ms=quantile(internal,50),p95_gap_ms=quantile(internal),
                longest_internal_ms=max(internal,default=None),longest_absence_ms=max((g["ms"] for g in gaps),default=0),
                mask_pairs={k:dict(count=len(v),median_iou=quantile(v,50),p05_iou=quantile(v,5))
                            for k,v in mask_pairs.items()})


def compare(clips):
    modes = exclusive = common = opposite_count = 0
    steps = []
    for first,second in clips:
        for a,b in zip(first["frames"],second["frames"],strict=True):
            x,y = a["production"],b["production"]
            modes += x["mode"] != y["mode"]
            exclusive += (x["offset"] is None) != (y["offset"] is None)
            if x["offset"] is not None and y["offset"] is not None:
                common += 1
                opposite_count += opposite(x,y)
                steps.append(abs(x["offset"]-y["offset"]))
    return dict(mode_disagreements=modes,one_target_only=exclusive,both_active=common,
                opposite=opposite_count,p95_difference=quantile(steps))

