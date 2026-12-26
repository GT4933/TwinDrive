"""V1 independent, named valid-pixel counts alongside the shared evaluator."""
from collections import Counter
import math
import numpy as np

from .split_data import SEMANTIC_PREFIX


def metrics(counts):
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    valid = tp + fp + fn + tn
    if not valid:
        raise ValueError("No valid semantic pixels")
    iou = tp / max(tp + fp + fn, 1)
    return dict(iou=iou, miou=(iou + tn / max(tn + fp + fn, 1))/2,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2*tp / max(2*tp + fp + fn, 1), pixel_accuracy=(tp + tn)/valid)


class SemanticReport:
    def __init__(self, names):
        self.remaining = set(names)
        if not names or len(names) != len(self.remaining) or any(
                not n.startswith(SEMANTIC_PREFIX) for n in names):
            raise ValueError("Expected unique semantic filenames")
        self.rows = {}

    def update(self, names, predictions, targets):
        for name, pred, target in zip(names, predictions, targets, strict=True):
            if name not in self.remaining:
                raise ValueError(f"Unexpected or repeated semantic frame {name}")
            if pred.shape != target.shape or pred.dtype != np.bool_:
                raise ValueError(f"Invalid prediction for {name}")
            road, bg, void = target == 1, target == 0, target == 255
            if np.all(void) or not np.all(road | bg | void):
                raise ValueError(f"Invalid semantic target for {name}")
            self.remaining.remove(name)
            self.rows[name] = dict(tp=int((road & pred).sum()), fn=int((road & ~pred).sum()),
                                   fp=int((bg & pred).sum()), tn=int((bg & ~pred).sum()),
                                   void=int(void.sum()))

    def finish(self, shared):
        if self.remaining:
            raise ValueError("Incomplete semantic evaluation")
        total = Counter()
        for row in self.rows.values():
            total.update(row)
        scores = metrics(total)
        for key in ("iou", "miou", "recall", "precision", "pixel_accuracy"):
            # The shared pixel accuracy uses a float32 division.
            if not math.isclose(scores[key], shared["semantic_road_"+key], abs_tol=1e-7):
                raise ValueError(f"Semantic {key} disagrees with the shared evaluator")
        return dict(images=len(self.rows), counts=dict(total), metrics=scores, frames=self.rows)


def paired(reference, candidate, groups, *, repeats=2000):
    """Paired road IoU difference in percentage points, resampling whole BDD groups."""
    if reference.keys() != candidate.keys() or reference.keys() != groups.keys():
        raise ValueError("Different semantic populations")
    index = {name: i for i, name in enumerate(sorted(set(groups.values())))}
    counts = np.zeros((len(index), 2, 2), dtype=np.int64)
    for name, group in groups.items():
        a, b = reference[name], candidate[name]
        if (a["void"], a["tp"]+a["fn"], a["tn"]+a["fp"]) != (
                b["void"], b["tp"]+b["fn"], b["tn"]+b["fp"]):
            raise ValueError(f"Semantic target coverage changed for {name}")
        for i, row in enumerate((a, b)):
            counts[index[group], i] += (row["tp"], row["tp"]+row["fp"]+row["fn"])

    def delta(data):
        iou = data[..., 0] / np.maximum(data[..., 1], 1)
        return 100 * (iou[..., 1] - iou[..., 0])

    rng = np.random.default_rng(42)
    draws = rng.integers(len(index), size=(repeats, len(index)))
    interval = np.percentile(delta(counts[draws].sum(axis=1)), [2.5, 97.5])
    return dict(road_iou_delta_pp=float(delta(counts.sum(axis=0))), interval95_pp=interval.tolist(),
                groups=len(index), repeats=repeats, seed=42)

