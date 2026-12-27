"""V2. Fresh primary-split FP32 counts and independent still-frame guidance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.src.evaluate_semantic import MODELS, checkpoint_spec
from src.postprocess.trajectory import TrajectoryEngine
from src.utils.checkpoints import load_model
from src.utils.evaluation import check_logits, evaluation_loader, fp32_evaluation
from src.utils.lane_evaluation import NamedValidation
from src.utils.prepare_lane_masks import OUTPUT
from src.utils.split_data import ROOT
from src.utils.v1_audit import MANIFEST, manifest

LANES = "91cc578b076aea3691f3c7775437ae4449cba45f260cc26897cbb831d86b8a27"


def counts(pred, truth):
    valid = truth != 255
    if not valid.any() or not np.all((truth[valid] == 0) | (truth[valid] == 1)):
        raise ValueError("Invalid target")
    tn, fp, fn, tp = np.bincount(2*truth[valid]+pred[valid], minlength=4)
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), void=int((~valid).sum()))


def measure(probs, truth, bdd):
    road, lane, ego = [p > .5 for p in probs]
    target, stripes, own = truth
    result = dict(road=counts(road, target))
    if bdd:
        result.update(lane=counts(lane, stripes), ego=counts(ego, own))
    data = TrajectoryEngine().process_frame(road.astype("uint8"), lane.astype("uint8"),
                                            (ego & road).astype("uint8"), probs[1])
    x, y = data["lane_center_x"], data["ref_y"]
    result.update(mode=data["mode"], target=x is not None, road_hit=None, ego_hit=None)
    if x is not None:
        x, y = round(x), round(y)
        if not (0 <= x < road.shape[1] and 0 <= y < road.shape[0] and road[y,x]):
            raise ValueError("Invalid guidance coordinates")
        result.update(x=x, y=y, road_hit=None if target[y,x] == 255 else bool(target[y,x]),
                      ego_hit=bool(own[y,x]) if bdd else None)
    return result


def predict(key, loader, device):
    run, expected = checkpoint_spec(key)
    path = Path(f"twin/weights_v2lf_run_{run}_seed42/best_model.pth")
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {key} weights")
    meta = dict(sha256=expected)
    model, _ = load_model("v2lf", path, device, metadata=meta)
    if meta["training_manifest_sha256"] != MANIFEST or meta["training_lane_manifest_sha256"] != (
            LANES if key in ("LF2","LR5") else MANIFEST):
        raise ValueError("Wrong training population")
    rows = {}
    with fp32_evaluation(device):
        for (images, road, lane, valid, ego), names in loader:
            logits = model(images.to(device))
            check_logits(logits, "V2")
            probs = [h[:,0].sigmoid().cpu().numpy() for h in logits]
            for i, name in enumerate(names):
                bdd = name.startswith("bdd100k_")
                if bdd != bool(valid[i]) or name in rows:
                    raise ValueError(name)
                rows[name] = measure([p[i] for p in probs], [t[i].numpy() for t in (road,lane,ego)], bdd)
            if len(rows) % 160 == 0:
                print(key, len(rows), flush=True)
    if list(rows) != loader.dataset.filenames or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Incomplete evaluation or changed weights")
    return dict(checkpoint=meta, frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lr5",action="store_true",help="Compare A and LR5")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hashes = {r["name"]: r["sha256"] for r in manifest() if r["split"] == "val"}
    if sha256((OUTPUT/"manifest.json").read_bytes()).hexdigest() != LANES:
        raise ValueError("Unexpected LF2 overlay")
    dataset = NamedValidation(ROOT/"val", is_train=False, with_ego=True, bdd_lane_root=OUTPUT,
                              validation_hashes=hashes)
    if dataset.filenames != sorted(hashes) or len(hashes) != 658:
        raise ValueError("Primary split changed")
    loader = evaluation_loader(dataset, device, 8, 0)
    results = {key: predict(key, loader, device) for key in ("A", "LR5" if args.lr5 else "LF2")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(manifest=MANIFEST, lanes=LANES, device=device.type, precision="FP32",
                       threshold=.5, results=results), f, allow_nan=False)
    print("Saved", args.output)


if __name__ == "__main__":
    main()

