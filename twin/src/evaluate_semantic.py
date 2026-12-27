"""V1. Score the five frozen g3 checkpoints on semantic road only, from project/."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import torch
from src.utils.checkpoints import load_model
from src.utils.dataset import validation_transform
from src.utils.evaluation import evaluate_batches, evaluation_loader
from src.utils.lane_evaluation import NamedValidation
from src.utils.semantic_evaluation import SemanticReport, paired
from src.utils.split_data import ROOT, SEMANTIC_VAL, Sample, check_membership
from src.utils.v1_audit import MANIFEST, intersections, manifest

MODELS = {
    "A": ("baseline_A", "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6"),
    "B": ("B", "9efa28651d62d7d2f8ba19fdd86714081775802682e11a9ef143b738da41ea08"),
    "C": ("baseline_yolop_0.25_C", "4199a71302cf5915eaab30a96d73b45d8207cc806e573c62e86ef99981f8c081"),
    "D": ("yolop_0.25_D", "1be2f9a5f8ff37325829b0220c03bd98f62d057940388c3a728d23f84bea3c1f"),
    "LF2": ("baseline_g3_lane_v1", "b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7"),
}


def population():
    rows = manifest()
    samples = [Sample(r["split"], r["name"], *map(Path, r["sources"])) for r in rows]
    check_membership(samples)
    overlap = intersections(samples)
    if any(any(v.values()) for v in overlap.values()) or len({r["sha256"][0] for r in rows}) != len(rows):
        raise ValueError("V1 split overlap or duplicate image pixels")
    hashes = {r["name"]: r["sha256"] for r in rows if r["split"] == SEMANTIC_VAL}
    groups = {s.name: s.group for s in samples if s.split == SEMANTIC_VAL}
    dataset = NamedValidation(ROOT / SEMANTIC_VAL, is_train=False, transform=validation_transform(),
                              validation_hashes=hashes)
    if len(hashes) != 941 or dataset.filenames != sorted(hashes):
        raise ValueError("Semantic holdout membership changed")
    return dataset, groups


def checkpoint_spec(name):
    if name == "LR5":
        from twin.src.lr6_video import EXPECTED
        return "lr5_tv70", EXPECTED
    return MODELS[name]


def score(name, loader, device):
    run, expected = checkpoint_spec(name)
    path = Path("twin") / f"weights_v2lf_run_{run}_seed42" / "best_model.pth"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Wrong checkpoint for {name}")
    meta = dict(path=path.as_posix(), sha256=expected)
    model, _ = load_model("v2lf", path, device, metadata=meta)
    if meta["training_manifest_sha256"] != MANIFEST or meta["update"] != {"LF2":4384,"LR5":4932}.get(name,5480):
        raise ValueError(f"Wrong training identity for {name}")
    report = SemanticReport(loader.dataset.filenames)
    _, shared = evaluate_batches(model, loader, device, semantic_report=report)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checkpoint changed during evaluation of {name}")
    result = report.finish(shared)
    print(name, result["metrics"], result["counts"], flush=True)
    return dict(checkpoint=meta, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON report")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--lr5",action="store_true",help="Compare A and LR5 only")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset, groups = population()
    loader = evaluation_loader(dataset, device, args.batch_size, workers=0)
    results = {name: score(name, loader, device) for name in (("A","LR5") if args.lr5 else MODELS)}
    comparisons = (("A","LR5"),) if args.lr5 else (
        ("A","B"), ("A","C"), ("A","D"), ("A","LF2"), ("C","D"), ("B","D"))
    pairs = {f"{b}_minus_{a}": paired(results[a]["frames"], results[b]["frames"], groups)
             for a, b in comparisons}
    manifest()
    body = dict(split=SEMANTIC_VAL, manifest_sha256=MANIFEST, precision="FP32", device=device.type,
                batch_size=args.batch_size, decision="sigmoid > 0.5", groups=groups, results=results, paired=pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(body, f, indent=2, allow_nan=False)
    print("Saved", args.output)


if __name__ == "__main__":
    main()

