"""Build fresh, verified TwinDrive splits. Run from project/."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

if __package__:
    from .split_data import FOLDERS, ROOT, YOLOP, catalog, read, render
    from .check_processed import verify
else:
    from split_data import FOLDERS, ROOT, YOLOP, catalog, read, render
    from check_processed import verify


def write_png(path, array):
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Failed to write {path}")


def matching_label(sample, image, road, previous):
    """Match IDD images exactly, allowing only the old binary encoding of void."""
    legacy = "idd_lite_" + sample.image.name.removesuffix("_image.jpg") + ".png"
    for name in (sample.name, legacy):
        path = previous / YOLOP / name
        if not path.is_file() or not np.array_equal(image, read(previous / "images" / name)):
            continue
        prior = read(previous / "masks_drivable" / name)
        if np.array_equal(prior, road) or np.array_equal(prior, np.where(road == 128, 0, road)):
            return path
    return None


def build(root=ROOT, project=Path("."), reuse=None):
    audit = {}
    samples = catalog(project, audit)
    if reuse and reuse.resolve().name != "train":
        raise ValueError("Only import pseudo labels from a training split")
    if reuse and not (reuse / YOLOP).is_dir():
        raise FileNotFoundError(reuse / YOLOP)
    preserve = reuse is not None and reuse.resolve() == (root / "train").resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{root.name}-build-", dir=root.parent))
    print(f"Building {len(samples)} samples in {stage}", flush=True)
    for split in sorted({s.split for s in samples}):
        for folder in FOLDERS:
            (stage / split / folder).mkdir(parents=True)
    if reuse:
        (stage / "train" / YOLOP).mkdir()

    def convert(s):
        arrays = render(s)
        for folder, arr in zip(FOLDERS, arrays):
            write_png(stage / s.split / folder / s.name, arr)
        row = {"split": s.split, "name": s.name, "sources": s.sources(), "domain": s.domain,
               "sha256": [hashlib.sha256(a).hexdigest() for a in arrays]}
        if reuse and s.split == "train" and s.domain == "idd":
            source = matching_label(s, *arrays[:2], reuse)
            target = stage / "train" / YOLOP / s.name
            if source is not None:
                target.write_bytes(source.read_bytes())
                row["pseudo_import"] = "matched"
            elif preserve:
                raise ValueError(f"Cannot preserve YOLOP mask for {s.name}: missing or mismatched pair")
            else:
                write_png(target, np.full_like(arrays[1], 128))
                row["pseudo_import"] = "ignored"
        return row

    # Only publish once every PNG has been decoded and verified. Keep the old
    # version as a sibling so an interrupted build never mixes in stale files.
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(tqdm(pool.map(convert, samples), total=len(samples), mininterval=15))
    (stage / "manifest.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    if audit:
        (stage / "semantic_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("Semantic assignments", Counter(audit.values()))
    summary = verify(stage, samples=samples, audit=audit, against_raw=True, pseudo=YOLOP if reuse else None)
    if preserve:
        original, rebuilt = reuse / YOLOP, stage / "train" / YOLOP
        names = {p.name for p in original.iterdir()}
        if names != {p.name for p in rebuilt.iterdir()}:
            raise ValueError("YOLOP file set changed during rebuild")
        for name in names:
            if (original / name).read_bytes() != (rebuilt / name).read_bytes():
                raise ValueError(f"YOLOP file changed during rebuild: {name}")
        print(f"Verified {len(names)} byte-identical YOLOP files", flush=True)
    (stage / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    backup = stage.with_name(stage.name.replace("-build-", "-previous-"))
    if root.exists():
        root.rename(backup)
        print(f"Previous version retained at {backup}")
    try:
        stage.rename(root)
    except OSError:
        if backup.exists() and not root.exists():
            backup.rename(root)
        raise
    print(f"Published {root}")
    return summary


def rebuild():
    """Legacy helpers rebuild the complete dataset to keep the manifest consistent."""
    train = ROOT / "train"
    build(reuse=train if (train / YOLOP).is_dir() else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-yolop-from", type=Path, metavar="TRAIN_DIR",
                        help="Import only YOLOP masks matching the training image and road pixels")
    cv2.setNumThreads(1)
    build(reuse=parser.parse_args().reuse_yolop_from)
