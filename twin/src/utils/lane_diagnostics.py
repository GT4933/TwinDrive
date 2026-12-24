"""LF5. Raw lane-head diagnostics at the evaluation resolution, independent of selection."""
from collections import Counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .audit_lane_masks import runs, sample_path

THRESHOLDS = tuple(i / 100 for i in range(10, 91, 5))
RADII = (1, 2, 3, 4, 5, 10)


def ratio(n, d):
    return n / d if d else 0.0


def scores(counts):
    """Divide after pooling. Empty pairs never earn perfect overlap."""
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    pred, truth = tp + fp, tp + fn
    result = dict(iou=ratio(tp, tp + fp + fn), precision=ratio(tp, pred),
                  recall=ratio(tp, truth), f1=ratio(2 * tp, pred + truth))
    for r in RADII:
        if f"pred_hit_{r}px" in counts:
            p = ratio(counts[f"pred_hit_{r}px"], pred)
            q = ratio(counts[f"target_hit_{r}px"], truth)
            result.update({f"precision_{r}px": p, f"recall_{r}px": q,
                           f"f1_{r}px": ratio(2 * p * q, p + q)})
    return result


def _distances(points, reference):
    if not len(reference):
        return np.full(len(points), np.inf)
    return cKDTree(reference).query(points)[0]


def _shape(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return dict(components=n - 1, small_components=int((stats[1:, cv2.CC_STAT_AREA] < 20).sum()),
                median_run_px=runs(mask))


def measure(probability, target):
    """One 2D probability field and a 0/1/255 tensor mask. Return counts, shape and sweep."""
    if (probability.ndim != 2 or probability.shape != target.shape or not probability.size
            or not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1
            or not np.isin(target, [0, 1, 255]).all()):
        raise ValueError("Expected aligned, finite lane probabilities and 0/1/ignore targets")
    valid = target != 255
    if not valid.any():
        raise ValueError("No valid lane pixels")
    truth = target == 1
    pred = (probability > 0.5) & valid
    total, positives = int(valid.sum()), int(truth.sum())
    sweep = {}
    for t in THRESHOLDS:
        active = probability > t
        tp = int(np.count_nonzero(active & truth))
        fp = int(np.count_nonzero(active & valid)) - tp
        sweep[t] = dict(tp=tp, fp=fp, fn=positives - tp, tn=total - positives - fp)
    counts = pixel_counts(pred, target)
    shape = {}
    for key, mask in (("pred", pred), ("target", truth)):
        shape.update({f"{key}_{k}": v for k, v in _shape(mask).items()})
    return counts, shape, sweep


def pixel_counts(pred, target):
    """Shared LF5/LF6 counts for one binary prediction and a 0/1/ignore target."""
    valid = target != 255
    truth = target == 1
    pred = pred & valid
    total, positives = int(valid.sum()), int(truth.sum())
    tp = int(np.count_nonzero(pred & truth))
    fp = int(pred.sum()) - tp
    counts = dict(tp=tp, fp=fp, fn=positives - tp, tn=total - positives - fp,
                  images=1, pixels=total, target_pixels=positives,
                  pred_pixels=int(pred.sum()), empty_targets=int(not positives),
                  empty_predictions=int(not pred.any()),
                  false_positive_images=int(not positives and pred.any()),
                  negative_fp_pixels=int(pred.sum()) if not positives else 0,
                  missed_images=int(positives > 0 and not pred.any()),
                  no_overlap_images=int(positives > 0 and not tp))
    # Work separately in each direction. A wide prediction can cover a narrow
    # target without every predicted pixel having support.
    p, g = np.argwhere(pred), np.argwhere(truth)
    for key, distances in (("pred", _distances(p, g)), ("target", _distances(g, p))):
        for r in RADII:
            counts[f"{key}_hit_{r}px"] = int(np.count_nonzero(distances <= r))
    return counts


def path_rows(name, label, pred):
    """Measure support along each independent JSON path, including curves and dashes."""
    height, width = pred.shape
    tree = cKDTree(np.argwhere(pred)[:, ::-1] + 0.5)
    for obj in label["frames"][0]["objects"]:
        if not obj["category"].startswith("lane/"):
            continue
        xy = sample_path(obj["poly2d"])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        n = max(1, int(np.ceil(arc[-1])))
        step = float(arc[-1] / n)
        s = (np.arange(n) + 0.5) * step
        points = np.column_stack([np.interp(s, arc, axis) for axis in xy.T])
        inside = ((points >= 0) & (points < (width, height))).all(axis=1)
        distance = tree.query(points)[0]
        hit = (distance <= 2) & inside
        missing = inside & ~hit
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        gaps = edges.reshape(-1, 2)
        internal = sum(1 for a, b in gaps if a and b < n and hit[a-1] and hit[b]
                       and (b - a) * step >= 5)
        length = int(inside.sum()) * step
        covered = int(hit.sum()) * step
        yield dict(name=name, object_id=obj["id"], category=obj["category"][5:],
                   style=obj["attributes"]["style"], direction=obj["attributes"]["direction"],
                   length_px=length, covered_2px=covered,
                   covered_5px=int(((distance <= 5) & inside).sum()) * step,
                   coverage_2px=ratio(covered, length) if length else None,
                   longest_miss_px=float(np.diff(gaps, axis=1).max(initial=0) * step),
                   internal_gaps_5px=internal)


def path_summary(rows):
    counts = Counter()
    for row in rows:
        counts["paths"] += 1
        if row["length_px"] > 0:
            counts["measurable"] += 1
            counts["unsupported_2px"] += int(not row["covered_2px"])
            counts["fragmented_2px"] += int(row["internal_gaps_5px"] > 0)
            for key in ("length_px", "covered_2px", "covered_5px"):
                counts[key] += row[key]
    return dict(counts, coverage_2px=ratio(counts["covered_2px"], counts["length_px"]),
                coverage_5px=ratio(counts["covered_5px"], counts["length_px"]))
