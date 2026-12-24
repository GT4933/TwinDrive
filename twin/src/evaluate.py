import os
import sys
import argparse
import math
import json
from pathlib import Path

# Project root (twin/) for src.*, and base_paper/ for the TwinLiteNet baseline
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in [ROOT, os.path.join(ROOT, "twin"), os.path.join(ROOT, "base_paper")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
from src.utils.checkpoints import load_model, resolve_weights
from src.utils.dataset import validation_transform
from src.utils.evaluation import base_binary, twin_binary, evaluate_batches, evaluation_loader, selection_score
from src.utils.lane_evaluation import LaneEvaluation
from src.utils.lane_versions import LEGACY, add_lane_version
from src.utils.prepare_lane_masks import digest
from src.utils.split_data import ROOT as DATA_ROOT


def build_model(arch, weights, device, *, metadata=None):
    """Returns (model, transform, to_binary) so both architectures run through the same metric code."""
    model, selected = load_model(arch, weights, device, metadata=metadata)
    base = selected == "base"
    return model, validation_transform(base=base), base_binary if base else twin_binary


def evaluate(arch, weights=None, data_dir=str(DATA_ROOT / "val"), batch_size=8, workers=4,
             *, lane_version=LEGACY, eval_json=None):
    weights = resolve_weights(arch, weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = dict(sha256=digest(weights.read_bytes()))
    model, transform, to_binary = build_model(arch, weights, device, metadata=checkpoint)
    lanes = LaneEvaluation(data_dir, lane_version, transform=transform, with_ego=arch in ("v2", "v2lf"))
    dataset = lanes.dataset
    loader = evaluation_loader(dataset, device, batch_size, workers)
    _, metrics = evaluate_batches(model, loader, device, to_binary=to_binary,
                                  description=f"Evaluating {arch}", lane_report=lanes)
    reports = lanes.finish(metrics)
    if digest(weights.read_bytes()) != checkpoint["sha256"]:
        raise ValueError("Checkpoint changed during evaluation")
    shared = {k: v for k, v in metrics.items() if not k.startswith("bdd_ll_")}
    by_version = {}
    print("=" * 65)
    print(f"  {arch} | {weights} | {len(dataset)} images from {data_dir} | FP32")
    print("-" * 65)
    for prefix, label in (("bdd_da", "BDD drivable"),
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
    for version, result in reports.items():
        values = {f"bdd_ll_{k}": result[k] for k in ("iou", "precision", "recall")}
        by_version[version] = dict(shared, **values)
        result["score"] = selection_score(by_version[version])
        print(f"  BDD lanes [{version}] | {result['images']} images | IoU {result['iou']:.6f} "
              f"| precision {result['precision']:.6f} | recall {result['recall']:.6f}")
        print(f"  F1 {result['f1']:.6f} | F1 @2px {result['f1_2px']:.6f} | F1 @5px {result['f1_5px']:.6f}")
        trained = checkpoint["training_lane_version"]
        suffix = ""
        if trained and version != trained:
            suffix = f" | cross-version diagnostic, trained on {trained}"
        elif checkpoint["training_lane_manifest_sha256"] != result["manifest_sha256"]:
            suffix = " | diagnostic, training and evaluation manifests differ or are unavailable"
        print(f"  BDD checkpoint score [{version}] | {result['score']:.6f}{suffix}")
    print("=" * 65)
    if eval_json is not None:
        report = dict(arch=arch, checkpoint=checkpoint, split=lanes.folder.name, images=len(dataset),
                      g3_manifest_sha256=lanes.manifests.get(lanes.folder.parent / "manifest.json"),
                      precision="FP32", device=device.type, batch_size=batch_size,
                      decision="argmax" if arch == "base" else "sigmoid > 0.5",
                      shared={k: v if math.isfinite(v) else None for k, v in shared.items()}, lanes=reports)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        path = Path(eval_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"Different evaluation report at {path}. Choose a fresh --eval-json path.")
        else:
            with path.open("x", encoding="utf-8") as file:
                file.write(payload)
        print(f"Evaluation report: {path}")
    return by_version if lane_version == "both" else metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score TwinDrive or the TwinLiteNet baseline with identical metrics")
    parser.add_argument("--arch", choices=["v1", "twin", "v2", "v2lf", "base"], required=True,
                        help="v1/twin = TwinDrive v1, v2 = TwinDrive v2, v2lf = v2 with full-res lane head, base = TwinLiteNet")
    parser.add_argument("--weights", help="Checkpoint path (v2lf defaults to g3 Experiment A)")
    parser.add_argument("--data-dir", type=str, default=str(DATA_ROOT / "val"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    add_lane_version(parser, evaluation=True)
    args = parser.parse_args()
    evaluate(**vars(args))
