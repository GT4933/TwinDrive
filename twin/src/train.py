import os
import sys
import math
from pathlib import Path
import argparse

# One math thread per process: each DataLoader worker otherwise starts a full OpenBLAS/OpenMP thread pool
# with its own buffers, which exhausted RAM on a 16 GB Windows machine. Must be set before numpy/torch load.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

# Ensure project root directory is added to Python's module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.models.twindrive_v1 import TwinDriveV1
from src.models.twindrive_v2 import TwinDriveV2, TwinDriveV2LaneFix
from src.utils.dataset import TwinDriveTrainingDataset, TwinLiteNetDataset
from src.utils.evaluation import evaluate_batches, evaluation_loader, selection_score
from src.utils.lane_versions import LEGACY, add_lane_version, lane_root
from src.utils.prepare_lane_masks import digest
from src.utils.semantic_supervision import add_semantic_arguments
from src.utils.pseudo_supervision import add_pseudo_arguments, resolve_pseudo_arguments, pseudo_suffix
from src.utils.split_data import ROOT as DATA_ROOT
from src.utils.check_processed import verify
from src.utils.training_stats import LossTotals, TaskLosses, checked_loss
from src.utils.training_options import add_schedule, validate_schedule
from src.utils.training_state import (EpochSampler, Progress, RunFiles, capture_rng, check_resume_options,
                                      provenance, restore_rng, seed_run)

ARCHS = {"v1": TwinDriveV1, "v2": TwinDriveV2, "v2lf": TwinDriveV2LaneFix}

# ---------------------------------------------------------
# 1. Custom Imbalance Loss Module (TwinLiteLoss)
# ---------------------------------------------------------
class DiceLoss(nn.Module):
    """
    Computes the Dice Coefficient Loss per sample or across the batch.
    """
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets, reduce=True):
        probs = torch.sigmoid(logits)

        # Calculate intersection and union per batch item (dim 1 and 2 are H and W)
        intersection = (probs * targets).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))

        dice_coeff = (2. * intersection + self.smooth) / (union + self.smooth)
        loss = 1. - dice_coeff

        if reduce:
            return loss.mean()
        return loss

class TverskyLoss(nn.Module):
    """
    Per-image soft Tversky loss: 1 - TP / (TP + alpha*FP + beta*FN).
    alpha > beta penalises false positives more (raises precision); alpha = beta = 0.5 is Dice.
    """
    def __init__(self, alpha=0.7, beta=0.3, smooth=1.0):
        super(TverskyLoss, self).__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth

    def forward(self, logits, targets, reduce=True):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        tp = (probs * targets).sum(dim=(1, 2))
        fp = (probs * (1 - targets)).sum(dim=(1, 2))
        fn = ((1 - probs) * targets).sum(dim=(1, 2))
        loss = 1. - (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return loss.mean() if reduce else loss

class TwinLiteLoss(nn.Module):
    """
    Multi-Task Loss with Domain-Gated Masking for Unlabeled Lanes.
    Returns a dict of per-task losses; TaskWeighting combines them into one number.
    """
    def __init__(self, lane_loss="dice", tversky_alpha=0.7, tversky_beta=0.3, lane_overlap_weight=1.5,
                 lane_focal_gamma=0.0):
        super(TwinLiteLoss, self).__init__()
        # reduction='none' allows us to isolate loss per image in the batch
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.dice = DiceLoss()
        self.lane_overlap = TverskyLoss(tversky_alpha, tversky_beta) if lane_loss == "tversky" else self.dice
        self.lane_overlap_weight = lane_overlap_weight
        # > 0 turns the lane BCE into focal BCE: easy (mostly background) pixels are down-weighted by (1 - p_t)^gamma
        self.lane_focal_gamma = lane_focal_gamma

    def _gated(self, logits, targets, valids, overlap, overlap_weight, focal_gamma=0.0,
               *, task, losses, normalize_fractional=False, stats=None):
        """
        Per-image BCE (or focal BCE) + overlap loss, averaged over the images whose labels exist (weighted by
        valids). Void pixels and unsupported targets are left out of both terms.
        """
        keep = (targets != TwinLiteNetDataset.LANE_IGNORE).float()
        targets = targets.clamp(max=1).float() * keep
        pixel_bce = self.bce(logits, targets)
        if focal_gamma > 0:
            pixel_bce = (1 - torch.exp(-pixel_bce)) ** focal_gamma * pixel_bce   # exp(-BCE) = p_t
        count = keep.sum(dim=(1, 2))
        bce = (pixel_bce * keep).sum(dim=(1, 2)) / count.clamp(min=1.0)
        # Ignored pixels get a large negative logit, i.e. probability 0, so they add nothing to the overlap term
        overlap_logits = logits.float().masked_fill(keep == 0, -1e4)
        per_image = bce + overlap_weight * overlap(overlap_logits, targets, reduce=False)
        weights = (count > 0).float()
        if valids is not None:
            weights = weights * valids
        if stats is not None:
            stats.add(task, per_image, weights, count)
        weight_sum = weights.sum()
        if normalize_fractional:
            # Even one semantic-only frame has a valid denominator below one.
            total = torch.where(weight_sum > 0, weight_sum, torch.ones_like(weight_sum))
        else:
            # Keep the original reduction for lane pseudo-labels and ego masks.
            total = weight_sum.clamp(min=1.0)
        losses.add(task, (per_image * weights).sum() / total, weight_sum)

    def forward(self, pred_drivable, pred_lanes, target_drivable, target_lanes, lane_valids=None,
                pred_ego=None, target_ego=None, *, road_weights=None, stats=None):
        # Heads output (B, 1, H, W) logits; drop the channel dim to match (B, H, W) targets
        drivable_logits = pred_drivable.squeeze(1)

        # ---------------------------------------------------
        # Relative road weights apply to the complete per-image BCE + Dice term.
        # ---------------------------------------------------
        losses = TaskLosses()
        self._gated(drivable_logits, target_drivable, road_weights, self.dice, 1.0,
                    normalize_fractional=True, stats=stats, task="drivable", losses=losses)

        # ---------------------------------------------------
        # Lane Line Loss (Domain-Gated via Selective Masking)
        # ---------------------------------------------------
        self._gated(pred_lanes.squeeze(1), target_lanes, lane_valids, self.lane_overlap,
                    self.lane_overlap_weight, self.lane_focal_gamma, stats=stats, task="lane", losses=losses)

        # Ego supervision is independent of lane quality. The dataset marks every
        # IDD and semantic-only ego pixel as ignored, even with pseudo lanes enabled.
        if pred_ego is not None:
            self._gated(pred_ego.squeeze(1), target_ego, None, self.dice, 1.0,
                        stats=stats, task="ego", losses=losses)
        return losses

class TaskWeighting(nn.Module):
    """
    'fixed': plain sum of task losses (the original recipe).
    'uncertainty': Kendall et al. (2018) learned weighting, total = sum(exp(-s_t) * L_t + s_t), where s_t is a
    learned log-variance per task. Both terms apply only to tasks with effective supervision.
    """
    def __init__(self, tasks, mode="fixed"):
        super(TaskWeighting, self).__init__()
        self.mode = mode
        self.tasks = list(tasks)
        if mode == "uncertainty":
            # Separate parameters let AdamW skip momentum and decay for absent heads
            # when zero_grad(set_to_none=True) clears the previous batch's gradients.
            self.log_vars = nn.ParameterDict({t: nn.Parameter(torch.zeros(())) for t in self.tasks})

    def forward(self, losses):
        if self.mode == "fixed":
            return sum(losses[t] for t in self.tasks)
        # Plain mappings of explicitly supplied losses have no coverage metadata.
        active = getattr(losses, "active", losses.keys())
        if not active:
            # Preserve a differentiable zero for a completely masked batch.
            return sum(losses.values()) * 0.
        return sum(torch.exp(-self.log_vars[t]) * losses[t] + self.log_vars[t]
                   for t in self.tasks if t in active)

    def weights(self):
        if self.mode == "fixed":
            return {t: 1.0 for t in self.tasks}
        return {t: float(torch.exp(-self.log_vars[t].detach())) for t in self.tasks}

def unpack(batch, device):
    """(images, drivable, lanes, lane_valids, ego-or-None) on device; ego exists only for with_ego datasets."""
    images, drivable, lanes, valids = (t.to(device, non_blocking=True) for t in batch[:4])
    ego = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
    return images, drivable, lanes, valids, ego

def compute_losses(model, criterion, images, drivable, lanes, valids, ego, *, road_weights=None, stats=None):
    outputs = model(images)
    pred_ego = outputs[2] if len(outputs) > 2 else None
    return outputs, criterion(outputs[0], outputs[1], drivable, lanes, valids, pred_ego, ego,
                              road_weights=road_weights, stats=stats)

# ---------------------------------------------------------
# 2. Validation Pass (dataset-level metrics, reported per domain)
# ---------------------------------------------------------
def validate(model, val_loader, criterion, weighting, device, threshold=0.5):
    """Use the same FP32 predictions as standalone evaluation, plus masked loss totals."""
    return evaluate_batches(model, val_loader, device, criterion=criterion, weighting=weighting,
                            threshold=threshold)

# ---------------------------------------------------------
# 3. Main Training Engine
# ---------------------------------------------------------
def subset(dataset, max_samples, seed=0):
    """Fixed random subset for quick smoke tests; returns the full dataset when max_samples is None."""
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    g = torch.Generator().manual_seed(seed)
    return Subset(dataset, torch.randperm(len(dataset), generator=g)[:max_samples].tolist())

def validation_subset(dataset, limit, seed):
    """Keep BDD coverage for selection and IDD coverage when the limit permits."""
    if limit is None or limit >= len(dataset):
        return dataset
    bdd, idd = [], []
    for idx, name in enumerate(dataset.filenames):
        (idd if name.startswith("idd_lite_") else bdd).append(idx)
    if not bdd:
        raise ValueError("Checkpoint selection requires BDD validation images")
    n = max(1, round(limit * len(bdd) / len(dataset)), limit - len(idd))
    if idd and limit > 1:
        n = min(n, limit - 1)
    g = torch.Generator().manual_seed(seed)
    def choose(pool, size):
        return [pool[i] for i in torch.randperm(len(pool), generator=g)[:size].tolist()]
    return Subset(dataset, choose(bdd, n) + choose(idd, limit - n))


def make_loaders(args, device, with_ego):
    overlay = lane_root(DATA_ROOT, args.lane_version)
    dataset = TwinDriveTrainingDataset(
        DATA_ROOT / "train", with_ego=with_ego, semantic_weight=args.semantic_weight, seed=args.seed,
        geometric_aug=args.geometric_aug, pseudo_lanes=args.pseudo_lanes,
        pseudo_weight=args.pseudo_weight, pseudo_dir_name=args.pseudo_dir, bdd_lane_root=overlay)
    selected = subset(dataset, args.max_train_samples, args.seed)
    if isinstance(selected, Subset):
        dataset.filenames = [dataset.filenames[i] for i in selected.indices]
    val = validation_subset(TwinLiteNetDataset(DATA_ROOT / "val", is_train=False, with_ego=with_ego,
                                               bdd_lane_root=overlay),
                            args.max_val_samples, args.seed)
    sampler = EpochSampler(len(dataset), args.seed)
    # Dedicated loader generators prevent worker creation from consuming model RNG.
    train_loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                              generator=torch.Generator().manual_seed(args.seed),
                              num_workers=args.workers, pin_memory=device.type == "cuda",
                              prefetch_factor=1 if args.workers else None,
                              persistent_workers=args.workers > 0)
    val_loader = evaluation_loader(val, device, args.batch_size, min(args.workers, 2), args.seed + 1)
    return train_loader, val_loader


def optimizer_update(loss, optimizer, scaler):
    """Return False on AMP overflow so skipped steps consume no schedule budget."""
    scaler.scale(loss).backward()
    if not scaler.is_enabled():
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise FloatingPointError("Non-finite gradient")
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= previous


def domain_id(name):
    if name.startswith("idd_lite_"):
        return LossTotals.domains.index("idd")
    if name.startswith("bdd_semantic_"):
        return LossTotals.domains.index("semantic")
    return LossTotals.domains.index("bdd")


def run_loop(args, files, model, criterion, weighting, optimizer, scheduler, scaler,
             train_loader, val_loader, device):
    """Validate at the requested cadence. Checkpoint at validation and epoch boundaries."""
    progress = Progress()
    stats = LossTotals()
    size = len(train_loader.dataset)
    batches = math.ceil(size / args.batch_size)
    if args.resume:
        saved = files.resume(args)
        progress = Progress(**saved["progress"])
        if saved["done"]:
            raise ValueError("This run has already completed its budget")
        model.load_state_dict(saved["model_state_dict"])
        weighting.load_state_dict(saved["weighting_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved["scaler_state_dict"])
        stats = LossTotals(saved["train_totals"], device)
        restore_rng(saved["rng"])
        if progress.batch == batches:
            progress.next_epoch()
            stats = LossTotals()
        del saved

    while True:
        train_loader.sampler.reset(progress.epoch, progress.batch * args.batch_size)
        names = train_loader.dataset.filenames
        domains = [domain_id(names[i]) for i in train_loader.sampler.order]
        domain_ids = torch.tensor(domains, device=device)
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {progress.epoch}", total=batches, initial=progress.batch, leave=False)
        for batch, road_weights in pbar:
            context = f"epoch {progress.epoch}, batch {progress.batch + 1}, updates {progress.updates}"
            lr = optimizer.param_groups[0]["lr"]
            if not math.isfinite(lr):
                raise FloatingPointError(f"Non-finite learning rate at {context}")
            optimizer.zero_grad(set_to_none=True)
            offset = progress.batch * args.batch_size
            stats.set_domains(domain_ids[offset:offset + args.batch_size])
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                _, losses = compute_losses(model, criterion, *unpack(batch, device),
                                           road_weights=road_weights.to(device, non_blocking=True), stats=stats)
                loss = checked_loss(losses, weighting, context)
            empty = weighting.mode == "uncertainty" and not losses.active
            try:
                success = not empty and optimizer_update(loss, optimizer, scaler)
            except FloatingPointError as exc:
                raise FloatingPointError(f"{exc} at {context}") from exc
            end_epoch = progress.batch + 1 == batches
            evaluate, done = progress.record(success, lr, args, scheduler, end_epoch)
            if not success:
                reason = "No supervised targets" if empty else "AMP overflow"
                tqdm.write(f"{reason}, skipped update at {context} (skipped {progress.skipped})")
            if not (evaluate or end_epoch):
                continue

            row = dict(epoch=progress.epoch, batch=progress.batch, epoch_complete=end_epoch,
                       updates=progress.updates, skipped_updates=progress.skipped,
                       epoch_updates=progress.epoch_updates, lr=progress.lr, first_lr=progress.first_lr)
            row.update(stats.report(weighting, "train"))
            seen = domains[:progress.batch * args.batch_size]
            row.update({f"seen_{name}": seen.count(i) for i, name in enumerate(LossTotals.domains)})
            metrics, val_loss = {}, None
            if evaluate:
                try:
                    val_loss, metrics = validate(model, val_loader, criterion, weighting, device)
                    score = selection_score(metrics)
                except (FloatingPointError, ValueError) as exc:
                    raise type(exc)(f"{exc} after epoch {progress.epoch}, batch {progress.batch}, "
                                    f"update {progress.updates}") from exc
                row.update(eval_precision="fp32", lane_version=args.lane_version,
                           val_loss=val_loss, score=score, **metrics)
                if score > progress.best_score:
                    progress.best_score, progress.best_update = score, progress.updates
                model.train()
            state = {
                "epoch": progress.epoch, "progress": vars(progress).copy(), "done": done,
                "train_totals": stats.totals, "rng": capture_rng(),
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                "weighting_state_dict": weighting.state_dict(), "val_loss": val_loss,
                "metrics": metrics, "best_score": progress.best_score,
            }
            files.save(state, row)
            summary = " | ".join(f"{key} {value:.5g}" for key, value in row.items()
                                 if key.endswith("_loss") or key.startswith(("bdd_", "idd_")))
            tqdm.write(f"Epoch {progress.epoch} batch {progress.batch} | updates {progress.updates} "
                       f"| skipped {progress.skipped} | LR {progress.lr:.6g} | {summary}")
            if done:
                files.require_best(progress.best_update)
                print(f"Training complete. Best score {progress.best_score:.5f} at update {progress.best_update}")
                return
        progress.next_epoch()
        stats = LossTotals()


def train(args):
    seed_run(args.seed)
    report = verify(pseudo=args.pseudo_dir if args.pseudo_lanes else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with_ego = args.arch in ("v2", "v2lf")
    identity = provenance(report, device)
    overlay = lane_root(DATA_ROOT, args.lane_version)
    if overlay is not None:
        identity["lane_manifest"] = digest((overlay / "manifest.json").read_bytes())
    train_loader, val_loader = make_loaders(args, device, with_ego)
    if overlay is not None:
        if digest((overlay / "manifest.json").read_bytes()) != identity["lane_manifest"]:
            raise ValueError("Lane manifest changed while building loaders")
        identity["lane_exclusions"] = sorted(train_loader.dataset.bdd_lane_exclusions)
    files = RunFiles(args, identity)
    print(f"{args.arch} on {device} | seed {args.seed} | train {len(train_loader.dataset)} "
          f"| val {len(val_loader.dataset)} | semantic weight {args.semantic_weight} "
          f"| pseudo weight {args.pseudo_weight if args.pseudo_lanes else 0} "
          f"| lanes {args.lane_version} | run {files.root}")
    model = ARCHS[args.arch]().to(device)
    if args.init_weights:
        init = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if init.get("args", {}).get("arch", "v1") != args.arch:
            raise ValueError(f"--init-weights '{args.init_weights}' is not a --arch {args.arch} checkpoint")
        model.load_state_dict(init["model_state_dict"])
    criterion = TwinLiteLoss(lane_loss=args.lane_loss, tversky_alpha=args.tversky_alpha, tversky_beta=args.tversky_beta,
                             lane_overlap_weight=args.lane_overlap_weight, lane_focal_gamma=args.lane_focal_gamma)
    tasks = ["drivable", "lane"] + (["ego"] if with_ego else [])
    weighting = TaskWeighting(tasks, mode=args.task_weighting).to(device)
    optimizer = optim.AdamW(list(model.parameters()) + list(weighting.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_updates or args.epochs,
                                                    eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    # Let exceptions and Ctrl+C propagate to the wrapper. Only a complete run may start evaluation.
    run_loop(args, files, model, criterion, weighting, optimizer, scheduler, scaler, train_loader, val_loader, device)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train TwinDrive (dual-head drivable + lane segmentation)")
    parser.add_argument("--arch", choices=sorted(ARCHS), default="v1",
                        help="v1 = original TwinDrive; v2 = skip decoders, stride 8, HFF, coordinate attention, ego head")
    add_schedule(parser, default_epochs=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak LR (matches the base paper's 5e-4)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, help="Checkpoint and log directory")
    add_semantic_arguments(parser)
    add_lane_version(parser)
    parser.add_argument("--resume", type=str, default="", help="Path to latest_model.pth to continue a run")
    parser.add_argument("--lane-loss", choices=["dice", "tversky"], default="dice",
                        help="Overlap term of the lane loss (tversky uses alpha=0.7 on FP, beta=0.3 on FN)")
    parser.add_argument("--tversky-alpha", type=float, default=0.7, help="Tversky weight on false positives")
    parser.add_argument("--tversky-beta", type=float, default=0.3, help="Tversky weight on false negatives")
    parser.add_argument("--lane-overlap-weight", type=float, default=1.5, help="Weight of the lane Dice/Tversky term")
    parser.add_argument("--lane-focal-gamma", type=float, default=0.0,
                        help="> 0 uses focal BCE for lanes (base paper uses 2); 0 = plain BCE")
    parser.add_argument("--task-weighting", choices=["fixed", "uncertainty"], default="fixed")
    parser.add_argument("--geometric-aug", action="store_true", help="Random scale/shift/rotate augmentation")
    add_pseudo_arguments(parser)
    parser.add_argument("--init-weights", type=str, default="", help="Start from a trained checkpoint (fine-tuning)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Random subset size, for smoke tests")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Random subset size, for smoke tests")
    args = parser.parse_args(argv)
    validate_schedule(parser, args)
    resolve_pseudo_arguments(parser, args)
    if args.resume and args.init_weights:
        parser.error("Choose either --resume or --init-weights")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    for key in ("tversky_alpha", "tversky_beta", "lane_overlap_weight", "lane_focal_gamma"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if args.lane_loss == "tversky" and args.tversky_alpha == args.tversky_beta == 0:
        parser.error("At least one Tversky coefficient must be positive")
    if any(n is not None and n < 1 for n in (args.max_train_samples, args.max_val_samples)):
        parser.error("Sample limits must be positive")
    if args.resume and args.out_dir is None:
        args.out_dir = str(Path(args.resume).parent)
    if args.out_dir is None:
        args.out_dir = "twin/weights_baseline" if args.semantic_weight == 0 else "twin/weights"
        args.out_dir += pseudo_suffix(args)
        if args.lane_version != LEGACY:
            args.out_dir += "_" + args.lane_version
    return args


if __name__ == "__main__":
    train(parse_args())
