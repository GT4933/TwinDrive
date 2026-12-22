import os
import sys
import argparse
import math

# Project root (twin/) for src.*, and base_paper/ for the TwinLiteNet baseline
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in [ROOT, os.path.join(ROOT, "twin"), os.path.join(ROOT, "base_paper")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils.dataset import TwinLiteNetDataset
from src.utils.evaluation import base_binary, twin_binary, evaluate_batches, evaluation_loader, selection_score
from src.utils.split_data import ROOT as DATA_ROOT


def build_model(arch, weights, device):
    """Returns (model, transform, to_binary) so both architectures run through the same metric code."""
    if arch in ("twin", "v1", "v2", "v2lf"):
        if arch in ("twin", "v1"):
            from src.models.twindrive_v1 import TwinDriveV1
            model = TwinDriveV1()
        else:
            from src.models.twindrive_v2 import TwinDriveV2, TwinDriveV2LaneFix
            model = TwinDriveV2LaneFix() if arch == "v2lf" else TwinDriveV2()
        # None selects the dataset's exact validation resize, normalization and tensor conversion.
        transform = None
        to_binary = twin_binary
    else:
        try:
            from base_paper.model.TwinLite import TwinLiteNet as BaseTwinLiteNet
        except ImportError:
            from model.TwinLite import TwinLiteNet as BaseTwinLiteNet
        model = BaseTwinLiteNet()
        # Base trains on RGB scaled to 0-1 (no mean/std) and outputs two-class logits
        transform = A.Compose([
            A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
            ToTensorV2()
        ], additional_targets={'drivable': 'mask', 'lanes': 'mask', 'ego': 'mask'})
        to_binary = base_binary

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    state = {k.replace("module.", "", 1): v for k, v in state.items()}  # strip DataParallel prefix
    model.load_state_dict(state)
    return model.to(device).eval(), transform, to_binary


def evaluate(arch, weights, data_dir=str(DATA_ROOT / "val"), batch_size=8, workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, to_binary = build_model(arch, weights, device)
    dataset = TwinLiteNetDataset(data_dir=data_dir, is_train=False, transform=transform,
                                 with_ego=arch in ("v2", "v2lf"))
    loader = evaluation_loader(dataset, device, batch_size, workers)
    _, metrics = evaluate_batches(model, loader, device, to_binary=to_binary,
                                  description=f"Evaluating {arch}")
    print("=" * 65)
    print(f"  {arch} | {weights} | {len(dataset)} images from {data_dir} | FP32")
    print("-" * 65)
    for prefix, label in (("bdd_da", "BDD drivable"), ("bdd_ll", "BDD lanes"),
                          ("bdd_ego", "BDD ego lane"), ("idd_da", "IDD drivable"),
                          ("semantic_road", "BDD semantic road")):
        fields = []
        for name, title in (("miou", "mIoU"), ("iou", "IoU"), ("precision", "precision"),
                            ("recall", "recall"), ("pixel_accuracy", "pixel accuracy")):
            value = metrics.get(f"{prefix}_{name}")
            if value is not None and math.isfinite(value):
                fields.append(f"{title} {value:.6f}")
        if fields:
            print(f"  {label} | " + " | ".join(fields))
    if all(math.isfinite(metrics.get(key, float("nan"))) for key in ("bdd_da_miou", "bdd_ll_iou")):
        print(f"  BDD checkpoint score | {selection_score(metrics):.6f}")
    print("=" * 65)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score TwinDrive or the TwinLiteNet baseline with identical metrics")
    parser.add_argument("--arch", choices=["v1", "twin", "v2", "v2lf", "base"], required=True,
                        help="v1/twin = TwinDrive v1, v2 = TwinDrive v2, v2lf = v2 with full-res lane head, base = TwinLiteNet")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=str(DATA_ROOT / "val"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.arch, args.weights, args.data_dir, args.batch_size, args.workers)
