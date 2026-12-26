"""Shared FP32 validation for TwinDrive checkpoint selection and standalone evaluation."""
from contextlib import contextmanager
import math

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .metrics import BinarySegMetric
from .split_data import SEMANTIC_PREFIX
from .training_stats import LossTotals, checked_loss


def evaluation_loader(dataset, device, batch_size, workers, seed=43):
    if batch_size < 1 or workers < 0:
        raise ValueError("Evaluation requires positive batch size and nonnegative workers")
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      generator=torch.Generator().manual_seed(seed),
                      prefetch_factor=1 if workers else None, num_workers=workers,
                      pin_memory=device.type == "cuda")


def _semantic_split(loader):
    dataset = getattr(loader, "dataset", None)
    if isinstance(dataset, Subset) and hasattr(dataset.dataset, "filenames"):
        names = [dataset.dataset.filenames[i] for i in dataset.indices]
    else:
        names = getattr(dataset, "filenames", ())
    count = sum(name.startswith(SEMANTIC_PREFIX) for name in names)
    if count and count != len(names):
        raise ValueError("Evaluate semantic road masks separately using g3/val_semantic")
    return bool(count)


@contextmanager
def fp32_evaluation(device):
    """Disable AMP and CUDA TF32 for evaluation only, including inside an outer autocast."""
    with torch.no_grad(), torch.amp.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        cudnn = torch.backends.cudnn
        matmul = torch.backends.cuda.matmul
        previous = (cudnn.conv.fp32_precision, matmul.fp32_precision, cudnn.benchmark, cudnn.deterministic)
        try:
            cudnn.conv.fp32_precision = matmul.fp32_precision = "ieee"
            cudnn.benchmark = False
            cudnn.deterministic = True
            yield
        finally:
            cudnn.conv.fp32_precision, matmul.fp32_precision, cudnn.benchmark, cudnn.deterministic = previous


def check_logits(outputs, context):
    """Reject invalid model output before thresholding can hide it as background."""
    if any(x.dtype != torch.float32 for x in outputs):
        raise ValueError(f"Expected FP32 logits in {context}")
    if not torch.stack([torch.isfinite(x).all() for x in outputs]).all():
        raise FloatingPointError(f"Non-finite logits in {context}")


def twin_binary(logits, threshold=0.5):
    return torch.sigmoid(logits[:, 0]) > threshold


def base_binary(logits, threshold=0.5):
    # The base-paper model has two class logits per pixel.
    return logits.argmax(dim=1) == 1


def _scores(prefix, meter, measures):
    return {f"{prefix}_{name}": getattr(meter, name)() if meter.num_pixels() else float("nan")
            for name in measures}


def selection_score(metrics):
    """Preserve the historical BDD-only checkpoint criterion."""
    score = (metrics["bdd_da_miou"] + metrics["bdd_ll_iou"]) / 2.0
    if not math.isfinite(score):
        raise ValueError("Checkpoint selection requires finite BDD road and lane metrics. Check validation coverage.")
    return score


def evaluate_batches(model, loader, device, *, criterion=None, weighting=None, threshold=0.5,
                     to_binary=twin_binary, description=None, lane_report=None, semantic_report=None):
    """Return optional global validation loss and split-wide metrics from a single pass."""
    if not 0 <= threshold <= 1:
        raise ValueError("Evaluation threshold must be in [0, 1]")
    if (criterion is None) != (weighting is None):
        raise ValueError("Supply both criterion and weighting to report validation losses")
    semantic = _semantic_split(loader)
    if semantic_report is not None and (not semantic or lane_report is not None):
        raise ValueError("Semantic reporting requires a separate named semantic loader")
    if semantic and criterion is not None:
        raise ValueError("The semantic holdout cannot be used for checkpoint selection")
    stats = LossTotals() if criterion is not None else None
    bdd, idd, lane, ego = (BinarySegMetric() for _ in range(4))
    model.eval()
    batches = tqdm(loader, desc=description) if description else loader
    seen = 0
    with fp32_evaluation(device):
        for index, batch in enumerate(batches, 1):
            if lane_report is not None or semantic_report is not None:
                batch, names = batch
            images = batch[0].to(device, dtype=torch.float32, non_blocking=True)
            road, lanes, valid = (t.to(device, non_blocking=True) for t in batch[1:4])
            target_ego = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
            outputs = model(images)
            seen += len(images)
            check_logits(outputs, f"validation batch {index}")
            pred = to_binary(outputs[0], threshold)
            if semantic:
                bdd.update(pred, road)
                if semantic_report is not None:
                    semantic_report.update(names, pred.cpu().numpy(), batch[1].numpy())
                continue

            is_bdd = valid > 0.5
            if stats is not None:
                stats.set_domains((~is_bdd).long())
                losses = criterion(outputs[0], outputs[1], road, lanes, valid,
                                   outputs[2] if len(outputs) > 2 else None, target_ego, stats=stats)
                checked_loss(losses, weighting, f"validation batch {index}")
            if is_bdd.any():
                bdd.update(pred[is_bdd], road[is_bdd])
                lane_pred = to_binary(outputs[1][is_bdd], threshold)
                lane.update(lane_pred, lanes[is_bdd])
                if lane_report is not None:
                    selected = [name for name, weight in zip(names, batch[3].tolist(), strict=True) if weight > 0.5]
                    lane_report.update(selected, lane_pred.cpu().numpy(), batch[2].numpy()[batch[3].numpy() > 0.5])
                if target_ego is not None:
                    ego.update(to_binary(outputs[2][is_bdd], threshold), target_ego[is_bdd])
            if (~is_bdd).any():
                idd.update(pred[~is_bdd], road[~is_bdd])

    if not seen:
        raise ValueError("Validation loader is empty")
    road_measures = ("miou", "iou", "precision", "recall", "pixel_accuracy")
    if semantic:
        return None, _scores("semantic_road", bdd, road_measures)

    metrics = _scores("bdd_da", bdd, road_measures)
    metrics.update(_scores("idd_da", idd, road_measures))
    metrics.update(_scores("bdd_ll", lane, ("iou", "precision", "recall")))
    if ego.num_pixels():
        metrics.update(_scores("bdd_ego", ego, ("miou", "iou")))
    if stats is None:
        return None, metrics
    summary = stats.report(weighting, "val")
    total = summary.pop("val_loss")
    metrics.update(summary)
    return total, metrics
