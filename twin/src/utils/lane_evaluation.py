"""LF6. Compare lane targets by filename using the same validation predictions."""
from collections import Counter
import json
from pathlib import Path

from .dataset import TwinLiteNetDataset
from .lane_diagnostics import pixel_counts, scores
from .lane_versions import LEGACY, LF2, VERSIONS, lane_root
from .prepare_lane_masks import digest, inventory, read
from .split_data import SEMANTIC_PREFIX, SEMANTIC_VAL, SIZE


class NamedValidation(TwinLiteNetDataset):
    """Keep filenames attached through batching, including the final partial batch."""
    def __getitem__(self, index):
        return super().__getitem__(index), self.filenames[index]


class LaneEvaluation:
    def __init__(self, data_dir, version, *, transform, with_ego):
        self.folder = Path(data_dir).resolve()
        self.versions = VERSIONS if version == "both" else (version,)
        self.primary = self.versions[-1]
        overlay = lane_root(self.folder.parent, self.primary)
        if overlay is not None and self.folder.name != "val":
            raise ValueError("LF2 evaluation requires the primary g3/val split")
        self.manifests = {}
        self.roots = {LEGACY: self.folder.parent, LF2: overlay}
        self.hashes = None
        manifest = self.folder.parent / "manifest.json"
        if manifest.is_file() or overlay is not None or self.folder.parent.name == LEGACY:
            if self.folder.name not in ("val", SEMANTIC_VAL):
                raise ValueError("Evaluation requires val or val_semantic")
            raw = manifest.read_bytes()
            self.manifests[manifest] = digest(raw)
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError("Use the parent g3/val image directory and choose masks with --lane-version")
            self.hashes = {r["name"]: r["sha256"] for r in rows if r["split"] == self.folder.name}
            if overlay is None:
                inventory(self.folder.parent)
        if overlay is not None:
            path = overlay / "manifest.json"
            raw = path.read_bytes()
            self.manifests[path] = digest(raw)
            self.expected = json.loads(raw)["summary"]["val"]
        self.dataset = NamedValidation(self.folder, is_train=False, transform=transform, with_ego=with_ego,
                                       bdd_lane_root=overlay, validation_hashes=self.hashes)
        names = self.dataset.filenames
        if self.hashes is not None and set(names) != self.hashes.keys():
            raise ValueError("Validation membership differs from g3 manifest")
        self.remaining = {n for n in names if not n.startswith(("idd_lite_", SEMANTIC_PREFIX))}
        self.counts = {v: Counter() for v in self.versions}

    def update(self, names, predictions, targets):
        for name, pred, target in zip(names, predictions, targets, strict=True):
            if name not in self.remaining:
                raise ValueError(f"Duplicate or unexpected BDD validation frame: {name}")
            self.remaining.remove(name)
            self.counts[self.primary].update(pixel_counts(pred, target))
            if len(self.versions) == 2:
                legacy = read(self.folder / "masks_lanes" / name)
                if legacy.shape != SIZE[::-1] or digest(legacy) != self.hashes[name][2]:
                    raise ValueError(f"Altered g3 lane mask: {name}")
                self.counts[LEGACY].update(pixel_counts(pred, legacy > 127))

    def finish(self, metrics):
        if self.remaining:
            raise ValueError("Incomplete BDD lane evaluation")
        for path, expected in self.manifests.items():
            if digest(path.read_bytes()) != expected:
                raise ValueError(f"Manifest changed during evaluation: {path}")
        if LF2 in self.counts:
            counts = self.counts[LF2]
            if (counts["images"] != self.expected["images"] or counts["empty_targets"] != self.expected["empty"]
                    or counts["target_pixels"] != self.expected["pixels"]):
                raise ValueError("Validation coverage differs from LF2 manifest")
        reports = {}
        for version, counts in self.counts.items():
            if not counts:
                continue
            values = scores(counts)
            if version == self.primary and any(values[k] != metrics[f"bdd_ll_{k}"]
                                               for k in ("iou", "precision", "recall")):
                raise ValueError("Lane diagnostic and validation counts disagree")
            path = self.roots[version] / "manifest.json"
            reports[version] = dict(manifest_sha256=self.manifests.get(path), **counts, **values)
        return reports
