"""V1 frozen semantic holdout and source replay. Run from project/."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .check_processed import verify
from .split_data import ROOT, SEMANTIC_VAL, YOLOP, catalog

MANIFEST = "2e98ade5173dcd84a03e6c719c4a3ca943070a20e922d61fa1dcc246c079a372"


def manifest():
    raw = (ROOT / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("V1 requires the frozen g3 manifest")
    return json.loads(raw)


def intersections(samples):
    holdout = [s for s in samples if s.split == SEMANTIC_VAL]
    result = {}
    for split in ("train", "val"):
        others = [s for s in samples if s.split == split]
        counts = {}
        for key in ("identity", "image", "group_key"):
            common = {getattr(s, key) for s in others} & {getattr(s, key) for s in holdout}
            counts[key] = len(common)
            if common and (split == "train" or key != "group_key"):
                raise ValueError(f"Holdout {key} overlap with {split}")
            if key == "group_key":
                counts["holdout_frames_in_shared_groups"] = sum(s.group_key in common for s in holdout)
        result[split] = counts
    return result


def audit():
    manifest()
    decisions = {}
    samples = catalog(audit=decisions)
    counts = Counter((s.split, s.domain) for s in samples)
    if counts != {("train","bdd"): 2976, ("train","idd"): 1403, ("train","semantic"): 3535,
                  ("val","bdd"): 454, ("val","idd"): 204, (SEMANTIC_VAL,"semantic"): 941}:
        raise ValueError(f"Unexpected g3 membership {counts}")
    overlap = intersections(samples)
    print("Holdout overlaps", overlap, flush=True)
    report = verify(samples=samples, audit=decisions, against_raw=True, pseudo=YOLOP)
    if report["manifest_sha256"] != MANIFEST or report["semantic_review_excluded"] != 30:
        raise ValueError("Unexpected g3 manifest or exclusion list")
    return dict(verification=report, holdout_overlap=overlap,
                holdout_groups=len({s.group_key for s in samples if s.split == SEMANTIC_VAL}))


if __name__ == "__main__":
    import argparse
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError(path)
    cv2.setNumThreads(1)
    result = audit()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

