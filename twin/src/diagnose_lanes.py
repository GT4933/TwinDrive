"""LF5. Compare raw v2lf predictions with both BDD validation targets in one pass."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import Subset
from tqdm import tqdm

# Use the same src.* imports as evaluate.py and the v2lf decoder.
TWIN = str(Path(__file__).resolve().parents[1])
if TWIN not in sys.path:
    sys.path.insert(0, TWIN)

from src.utils.audit_lane_masks import write_csv
from src.utils.checkpoints import PROJECT, REFERENCE, load_model
from src.utils.dataset import TwinLiteNetDataset
from src.utils.evaluation import check_logits, evaluation_loader, fp32_evaluation
from src.utils.lane_diagnostics import THRESHOLDS, measure, path_rows, path_summary, scores
from src.utils.prepare_lane_masks import OUTPUT, ROOT, digest, inventory, read
from src.utils.split_data import SIZE

OUT = PROJECT / "outputs/lf5_lane_diagnostics"
VERSIONS = (ROOT.name, OUTPUT.name)


def predictions(model, loader, device, recipe=None):
    model.eval()
    with fp32_evaluation(device):
        for batch in tqdm(loader, desc="BDD lanes", mininterval=10):
            images, road, masks, valid = batch[:4]
            if not (valid == 1).all():
                raise ValueError("Expected human BDD validation masks only")
            if recipe is not None:
                from src.utils.lane_research import probe_batch
                probs, probes = probe_batch(model, images.to(device), road.to(device),
                                            masks.to(device), batch[4].to(device), recipe)
                yield from zip(probs, masks.numpy(), probes, strict=True)
                continue
            outputs = model(images.to(device, dtype=torch.float32))
            check_logits(outputs, "LF5")
            if outputs[1].shape != (len(images), 1, *masks.shape[1:]):
                raise ValueError("Expected one full-resolution lane logit per pixel")
            probs = outputs[1][:, 0].sigmoid().cpu().numpy()
            yield from zip(probs, masks.numpy(), strict=True)


def sources(row, entry):
    name = row["name"]
    folder = PROJECT / ROOT / "val"
    image = read(folder / "images" / name)
    old = read(folder / "masks_lanes" / name)
    raw = (PROJECT / entry["source"]).read_bytes()
    if (image.shape != (*SIZE[::-1], 3) or old.shape != SIZE[::-1]
            or digest(image) != row["sha256"][0] or digest(old) != row["sha256"][2]
            or digest(raw) != entry["json_sha256"]):
        raise ValueError(f"Changed BDD image, mask or annotation for {name}")
    label = json.loads(raw)
    if "bdd100k_" + label["name"] + ".png" != name:
        raise ValueError(f"Wrong BDD annotation for {name}")
    return old > 127, label


def grouped(rows, keys, summarize):
    result = {}
    for key in keys:
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        result[key] = {name: summarize(items) for name, items in sorted(groups.items())}
    return result


def pooled(rows):
    total = Counter()
    for counts in rows:
        total.update(counts)
    return dict(total, **scores(total),
                target_fraction=total["target_pixels"] / total["pixels"],
                pred_fraction=total["pred_pixels"] / total["pixels"])


def collect(records):
    frames, paths = [], []
    totals = {v: [] for v in VERSIONS}
    sweeps = {(v, t): Counter() for v in VERSIONS for t in THRESHOLDS}
    for name, prob, legacy, lf2, label in records:
        attrs = {k: label["attributes"][k] for k in ("timeofday", "weather", "scene")}
        for version, target in zip(VERSIONS, (legacy, lf2)):
            counts, shape, sweep = measure(prob, target)
            frames.append(dict(version=version, name=name, **attrs, **counts, **scores(counts), **shape))
            totals[version].append(dict(**attrs, counts=counts))
            for t, cm in sweep.items():
                sweeps[version, t].update(cm)
        paths.extend(path_rows(name, label, prob > 0.5))
    thresholds = [dict(version=v, threshold=t, **cm, **scores(cm)) for (v, t), cm in sweeps.items()]
    summary = {}
    for version, items in totals.items():
        summary[version] = pooled(item["counts"] for item in items)
        summary[version]["by_condition"] = grouped(
            items, ("timeofday", "weather", "scene"), lambda group: pooled(r["counts"] for r in group))
    summary["paths"] = path_summary(paths)
    summary["paths"].update(grouped(paths, ("category", "style", "direction"), path_summary))
    return summary, {"frames.csv": frames, "thresholds.csv": thresholds, "paths.csv": paths}


def publish(dest, summary, tables):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".lf5-") as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for name, rows in tables.items():
            write_csv(stage / name, rows)
        summary["csv_sha256"] = {name: digest((stage / name).read_bytes()) for name in tables}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        if not dest.exists():
            stage.rename(dest)
        elif any(not (dest / file.name).is_file() or (dest / file.name).read_bytes() != file.read_bytes()
                 for file in stage.iterdir()):
            raise FileExistsError(f"Different report at {dest}. Choose a new --out-dir.")


def diagnose(weights, dest, batch_size, workers, device, *, lr=False):
    root, overlay = PROJECT / ROOT, PROJECT / OUTPUT
    parent, rows = inventory(root)
    manifest = (overlay / "manifest.json").read_bytes()
    info = json.loads(manifest)
    entries = {r["name"]: r for r in info["masks"] if r["split"] == "val"}
    hashes = {r["name"]:r["sha256"] for r in rows if r["split"]=="val"}
    dataset = TwinLiteNetDataset(root / "val", is_train=False, bdd_lane_root=overlay,
                                 with_ego=lr, validation_hashes=hashes if lr else None)
    indices = [i for i, name in enumerate(dataset.filenames) if name in dataset.bdd_lanes]
    names = [dataset.filenames[i] for i in indices]
    selected = {r["name"]: r for r in rows if r["split"] == "val"}
    if not names or len(names) != len(selected) or set(names) != selected.keys() or entries.keys() != selected.keys():
        raise ValueError("Incomplete BDD validation set")
    loader = evaluation_loader(Subset(dataset, indices), device, batch_size, workers)
    checkpoint = digest(weights.read_bytes())
    metadata = {}
    model, arch = load_model("v2lf", weights, device, metadata=metadata)
    probes, recipe = {}, None
    if lr:
        from src.utils.lane_probes import loss_recipe
        from src.utils.lane_research import summarize
        recipe = loss_recipe(torch.load(weights,map_location="cpu",weights_only=True)["args"])
        version = metadata["training_lane_version"]
        if (version not in VERSIONS or metadata["training_manifest_sha256"] != parent
                or metadata["training_lane_manifest_sha256"] != (parent if version==ROOT.name else digest(manifest))):
            raise ValueError("LR checkpoint and dataset identities differ")
        model.requires_grad_(False)

    def records():
        for name, item in zip(names, predictions(model, loader, device, recipe), strict=True):
            prob, mask = item[:2]
            if lr:
                probes[name] = item[2]
            old, label = sources(selected[name], entries[name])
            yield name, prob, old, mask, label

    summary, tables = collect(records())
    if lr:
        frames = [r for r in tables["frames.csv"] if r["version"]==OUTPUT.name]
        summary["lr"], tables["losses.csv"] = summarize(frames,tables["paths.csv"],probes,recipe)
        summary["lr"].update(checkpoint=metadata,target=OUTPUT.name)
    expected = info["summary"]["val"]
    current = summary[OUTPUT.name]
    if (current["images"] != expected["images"] or current["target_pixels"] != expected["pixels"]
            or current["empty_targets"] != expected["empty"]
            or summary["paths"]["paths"] != sum(expected["categories"].values())):
        raise ValueError("LF5 coverage disagrees with LF2 manifest")
    if (parent != digest((root / "manifest.json").read_bytes()) or manifest != (overlay / "manifest.json").read_bytes()
            or checkpoint != digest(weights.read_bytes())):
        raise ValueError("Inputs changed during LF5")
    summary.update(arch=arch, checkpoint_sha256=checkpoint, g3_manifest_sha256=parent,
                   lane_manifest_sha256=digest(manifest), split="bdd/val", threshold=0.5,
                   size=list(SIZE), precision="FP32", device=str(device), batch_size=batch_size)
    publish(dest, summary, tables)
    if lr:
        for key, group in summary["lr"]["marking"].items():
            print(f"{key} | {group['paths']} paths | 2 px coverage {group['coverage_2px']:.2%}")
        for key, group in summary["lr"]["density"].items():
            print(f"{key} | {group['images']} images | FP {group['fp']} | FN {group['fn']}")
        loss = summary["lr"]["loss"]
        print(f"Lane loss {loss['means']['current']:.6f} | foreground gradient share "
              f"{loss['foreground_gradient_share']['current']}")
    for v in VERSIONS:
        m = summary[v]
        print(f"{v} | {m['images']} images | IoU {m['iou']:.6%} | F1 {m['f1']:.6%} "
              f"| F1 within 2 px {m['f1_2px']:.6%} | F1 within 5 px {m['f1_5px']:.6%}")
    print(f"Lane diagnostics: {dest}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=REFERENCE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--lr", action="store_true",
                        help="Include LR1–LR3 marking, sparse/empty and frozen loss diagnostics")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dest = args.out_dir or (PROJECT / "outputs/lr_lane_diagnostics" if args.lr else OUT)
    if args.lr:
        torch.set_num_threads(1)
    diagnose(args.weights, dest, args.batch_size, args.workers, torch.device(args.device), lr=args.lr)
