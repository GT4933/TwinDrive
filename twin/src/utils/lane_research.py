"""LR1–LR3. Summaries on original paths and common LF2 validation masks."""
from collections import defaultdict
import math
from statistics import fmean, median

import torch
from .lane_diagnostics import path_summary, scores
from .lane_raster import CATEGORIES
from .lane_probes import gradients


def density(positive, total):
    if not 0 <= positive <= total or total <= 0:
        raise ValueError("Invalid lane pixel count")
    return "empty" if positive == 0 else "sparse" if positive * 200 <= total else "regular"


def marking(category):
    if category not in CATEGORIES:
        raise ValueError(f"Unknown marking {category}")
    return {"crosswalk":"crosswalk", "road curb":"curb"}.get(category, "paint")


def group_paths(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    result = {}
    for name, items in sorted(groups.items()):
        stats = path_summary(items)
        stats.update(images=len({r["name"] for r in items}),
                     internal_gaps_5px=sum(r["internal_gaps_5px"] for r in items))
        result[name] = stats
    return result


def probe_batch(model, images, road, masks, ego, recipe):
    features = model.encoder(images)
    z, fields = gradients(model, features, images.shape[-2:], (road,masks,ego), recipe)
    values = torch.stack([v.double() for v in fields.values()],1)
    if not torch.isfinite(values).all() or not torch.isfinite(z).all():
        raise ValueError("Non-finite LR diagnostic")
    return z.sigmoid().cpu().numpy(), [dict(zip(fields,row)) for row in values.tolist()]


def losses(rows):
    means = {k:fmean(r[k] for r in rows) for k in rows[0]}
    if not all(math.isfinite(v) for v in means.values()):
        raise ValueError("Non-finite loss")
    shares = {}
    for term in ("current","pixel","overlap","focal","bce","tv90","tv70","dice"):
        fg,bg = means[term+"_fg"],means[term+"_bg"]
        shares[term] = fg/(fg+bg) if fg+bg else None
    return dict(images=len(rows),means=means,foreground_gradient_share=shares,
                median_norm={k:median(r[k] for r in rows) for k in means if k.startswith("norm_")})


def summarize(frames,paths,probes,recipe):
    if len({f["name"] for f in frames})!=len(frames) or set(probes)!={f["name"] for f in frames}:
        raise ValueError("Duplicate or mismatched LR population")
    if any(p["name"] not in probes for p in paths):
        raise ValueError("Unexpected path source")
    groups = defaultdict(list)
    table = []
    for frame in frames:
        name = frame["name"]
        group = density(frame["target_pixels"], frame["pixels"])
        groups[group].append(frame)
        table.append(dict(name=name, density=group, positives=frame["target_pixels"], **probes[name]))
    cohorts = {}
    for key, items in groups.items():
        total = {field:sum(r[field] for r in items) for field in (
            "tp","fp","fn","tn","target_pixels","pred_pixels","no_overlap_images",
            "empty_predictions","false_positive_images","target_hit_2px")}
        metrics = scores(total) if key!="empty" else {k:None for k in ("precision","recall","iou","f1")}
        cohorts[key] = dict(images=len(items), **total, **metrics,
            recall_2px=total["target_hit_2px"]/total["target_pixels"] if total["target_pixels"] else None,
            fp_per_image=total["fp"]/len(items),
            false_activation_rate=total["false_positive_images"]/len(items) if key=="empty" else None,
            loss=losses([probes[r["name"]] for r in items]))
    report = dict(recipe=recipe, sparse_max_fraction=.005,
                  marking=group_paths(paths,lambda r:marking(r["category"])),
                  category=group_paths(paths,lambda r:r["category"]),
                  density=cohorts, loss=losses(list(probes.values())))
    return report,table
