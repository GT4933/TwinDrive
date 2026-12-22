"""Verify all processed splits before training. Use --against-raw to replay conversion."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

if __package__:
    from .pseudo_supervision import yolop_exclusions
    from .split_data import FOLDERS, ROOT, SIZE, SPLITS, YOLOP, catalog, check_membership, read, render
    from .split_data import REVIEW_EXCLUDED, reviewed_exclusions
else:
    from pseudo_supervision import yolop_exclusions
    from split_data import FOLDERS, ROOT, SIZE, SPLITS, YOLOP, catalog, check_membership, read, render
    from split_data import REVIEW_EXCLUDED, reviewed_exclusions


def exact_files(folder, names):
    actual = {p.name for p in folder.iterdir()}
    if actual != names:
        raise ValueError(f"{folder}: missing {sorted(names - actual)[:3]}, extra {sorted(actual - names)[:3]}")


def verify(root=ROOT, *, samples=None, audit=None, against_raw=False, pseudo=None):
    if samples is None:
        audit = {}
        samples = catalog(audit=audit)
    counts = check_membership(samples)
    audit_path = root / "semantic_audit.json"
    recorded = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    if audit is not None and recorded != audit:
        raise ValueError("Semantic assignments disagree with the raw catalog and review list")
    excluded = reviewed_exclusions()
    if any(s.split == "train" and s.name in excluded for s in samples):
        raise ValueError("Reviewed semantic exclusion found in training")
    manifest = (root / "manifest.json").read_bytes()
    rows = json.loads(manifest)
    records = {r["name"]: r for r in rows}
    if len(rows) != len(samples) or set(records) != {s.name for s in samples}:
        raise ValueError("Manifest and raw sample IDs differ. Rebuild with prepare_data.py.")
    splits = sorted({s.split for s in samples})
    for split in splits:
        names = {s.name for s in samples if s.split == split}
        for folder in FOLDERS:
            exact_files(root / split / folder, names)
        if split != "train" and any((root / split).glob("masks_lanes_pseudo*")):
            raise ValueError("Pseudo labels must not be in validation")
    lane_exclusions = yolop_exclusions() if pseudo and pseudo.casefold() == YOLOP.casefold() else frozenset()
    if pseudo:
        if Path(pseudo).name != pseudo or pseudo in (".", ".."):
            raise ValueError("Expected a pseudo-mask directory name under train/")
        exact_files(root / "train" / pseudo,
                    {s.name for s in samples if s.domain == "idd" and s.split == "train"})

    def check(s):
        row = records[s.name]
        if row["split"] != s.split or row["sources"] != s.sources() or row.get("domain") != s.domain:
            raise ValueError(f"Wrong split or source: {s.name}")
        arrays = []
        for folder in FOLDERS:
            path = root / s.split / folder / s.name
            arr = read(path)
            expected = SIZE[::-1] + ((3,) if folder == "images" else ())
            if arr.dtype != np.uint8 or arr.shape != expected:
                raise ValueError(f"Invalid shape or dtype: {path}")
            if s.domain in ("semantic", "idd") and folder == "masks_drivable":
                if np.all(arr == 128) or np.any((arr != 0) & (arr != 128) & (arr != 255)):
                    raise ValueError(f"Invalid {s.domain} road mask: {path}")
            elif folder != "images" and np.any((arr != 0) & (arr != 255)):
                raise ValueError(f"Nonbinary mask: {path}")
            arrays.append(arr)
        hashes = [hashlib.sha256(a).hexdigest() for a in arrays]
        if hashes != row["sha256"]:
            raise ValueError(f"Changed image or mask: {s.name}")
        if against_raw and any(not np.array_equal(a, b) for a, b in zip(arrays, render(s))):
            raise ValueError(f"Processed pixels disagree with raw input: {s.name}")
        void_pixels = 0
        if s.domain == "idd":
            # Old binary IDD masks can match their manifest while losing all void pixels.
            ids = cv2.resize(read(s.road), SIZE, interpolation=cv2.INTER_NEAREST)
            if not np.array_equal(arrays[1] == 128, ids == 255):
                raise ValueError(f"IDD void pixels disagree with raw labels: {s.name}")
            void_pixels = int(np.count_nonzero(arrays[1] == 128))
        if s.domain != "bdd" and (arrays[2].any() or arrays[3].any()):
            raise ValueError(f"Nonzero lane/ego placeholder: {s.name}")
        status = pseudo_digest = None
        if pseudo and s.domain == "idd" and s.split == "train":
            path = root / "train" / pseudo / s.name
            data = path.read_bytes()
            pseudo_digest = hashlib.sha256(data).hexdigest()
            mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
            if mask is None or mask.shape != SIZE[::-1] or mask.dtype != np.uint8 or np.any(
                    (mask != 0) & (mask != 128) & (mask != 255)):
                raise ValueError(f"Invalid pseudo mask: {path}")
            if s.name in lane_exclusions:
                status = "review_excluded"
            elif np.any((mask != 128) & (arrays[1] != 128)):
                status = "supervised"
            else:
                status = "ignored"
        return hashes[0], status, bool(arrays[2].any()), void_pixels, pseudo_digest

    seen, labels, lanes = {}, Counter(), Counter()
    pseudo_hashes = []
    void_frames, void_totals = Counter(), Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = pool.map(check, samples)
        for s, result in tqdm(zip(samples, results), total=len(samples), mininterval=15):
            digest, status, has_lines, void_pixels, pseudo_digest = result
            void_frames[s.split] += void_pixels > 0
            void_totals[s.split] += void_pixels
            if digest in seen:
                raise ValueError(f"Duplicate image pixels: {seen[digest]} and {s.name}")
            seen[digest] = s.name
            if status:
                labels[status] += 1
                pseudo_hashes.append((s.name, pseudo_digest))
            lanes[s.split] += has_lines
    if not all(lanes[split] for split in SPLITS):
        raise ValueError("No positive BDD lane annotations in a split")
    ids = {split: {s.identity for s in samples if s.split == split} for split in splits}
    groups = {split: {s.group_key for s in samples if s.split == split} for split in splits}
    held_out = [split for split in splits if split != "train"]
    report = {split: {"bdd": counts[split, "bdd"], "idd": counts[split, "idd"],
                      "bdd_semantic_only": counts[split, "semantic"],
                      "total": len(ids[split]), "bdd_nonempty_lanes": lanes[split]}
              for split in splits}
    for split in SPLITS:
        report[split].update(idd_frames_with_void=void_frames[split], idd_void_pixels=void_totals[split])
    report.update(manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  pseudo_sha256=hashlib.sha256(json.dumps(sorted(pseudo_hashes)).encode()).hexdigest() if pseudo else None,
                  unique_images=len(seen), duplicate_pixels=len(samples) - len(seen),
                  semantic_review_excluded=sum(v == REVIEW_EXCLUDED for v in recorded.values()),
                  shared_ids=len(ids["train"] & set().union(*(ids[k] for k in held_out))),
                  shared_groups=len(groups["train"] & set().union(*(groups[k] for k in held_out))),
                  pseudo_train=dict(labels), compared_against_raw=against_raw)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against-raw", action="store_true")
    parser.add_argument("--pseudo-dir")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pseudo = args.pseudo_dir or (YOLOP if (ROOT / "train" / YOLOP).exists() else None)
    summary = verify(against_raw=args.against_raw, pseudo=pseudo)
    if args.against_raw:
        (ROOT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
