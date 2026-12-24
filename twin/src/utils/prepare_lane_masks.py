"""Build or verify LF2 BDD masks separately from the frozen g3 data. Run from project/."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

if __package__:
    from .lane_raster import POLICY, SOURCE_SIZE, render_label
    from .split_data import ROOT, SIZE, SPLITS, Sample, check_membership, read
else:
    from lane_raster import POLICY, SOURCE_SIZE, render_label
    from split_data import ROOT, SIZE, SPLITS, Sample, check_membership, read

LABELS = Path("data/raw/bdd100k_labels/100k")
OUTPUT = ROOT.with_name(POLICY["version"])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(root):
    """Use only the established g3 population, including its semantic group reservations."""
    data = (root / "manifest.json").read_bytes()
    rows = json.loads(data)
    samples = [Sample(row["split"], row["name"], *map(Path, row["sources"])) for row in rows]
    check_membership(samples)
    if len({row["sha256"][0] for row in rows}) != len(rows):
        raise ValueError("Duplicate image pixels in g3 manifest")
    selected = []
    for row, sample in zip(rows, samples):
        if row["domain"] != sample.domain:
            raise ValueError(f"Incorrect domain for {sample.name}")
        if sample.domain != "bdd":
            continue
        if (sample.name != f"bdd100k_{sample.image.stem}.png" or sample.lane.stem != sample.image.stem
                or sample.lane.parent.name != sample.split):
            raise ValueError(f"Invalid BDD identity or split for {sample.name}")
        selected.append(row)
    return digest(data), selected


def _convert(row, project, dest, write):
    split, name = row["split"], row["name"]
    image_path = project / row["sources"][0]
    source = LABELS / split / (image_path.stem + ".json")
    try:
        raw = (project / source).read_bytes()
        mask, counts = render_label(json.loads(raw), image_path.stem)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{source}: {error}") from error
    image = read(image_path, cv2.IMREAD_COLOR)
    if image.shape[:2] != SOURCE_SIZE[::-1] or digest(cv2.resize(image, SIZE)) != row["sha256"][0]:
        raise ValueError(f"Source image does not match g3: {image_path}")
    path = dest / split / "masks_lanes" / name
    if write and not cv2.imwrite(str(path), mask):
        raise OSError(f"Could not write {path}")
    saved = read(path)
    if saved.dtype != np.uint8 or not np.array_equal(saved, mask):
        raise ValueError(f"Lane mask differs from JSON rendering: {path}")
    return {"name": name, "split": split, "source": source.as_posix(), "json_sha256": digest(raw),
            "mask_sha256": digest(mask), "pixels": cv2.countNonZero(mask), "categories": counts}


def _check_files(dest, records):
    for split in SPLITS:
        expected = {r["name"] for r in records if r["split"] == split}
        actual = {p.name for p in (dest / split / "masks_lanes").iterdir()}
        if actual != expected:
            raise ValueError(f"Unexpected {split} mask set: {sorted(actual ^ expected)[:3]}")


def _process(project, dest, write):
    root = project / ROOT
    parent_hash, selected = inventory(root)
    if write:
        for split in SPLITS:
            (dest / split / "masks_lanes").mkdir(parents=True)

    def convert(row):
        return _convert(row, project, dest, write)

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(tqdm(pool.map(convert, selected), total=len(selected), mininterval=15))
    _check_files(dest, records)
    if digest((root / "manifest.json").read_bytes()) != parent_hash:
        raise ValueError("g3 changed during conversion")
    summary = {}
    for split in SPLITS:
        rows = [r for r in records if r["split"] == split]
        counts = Counter()
        for row in rows:
            counts.update(row["categories"])
        if not counts:
            raise ValueError(f"No positive lane labels for {split}")
        summary[split] = {"images": len(rows), "empty": sum(r["pixels"] == 0 for r in rows),
                          "pixels": sum(r["pixels"] for r in rows), "categories": dict(counts)}
    result = {"policy": POLICY, "g3_manifest_sha256": parent_hash, "summary": summary, "masks": records}
    path = dest / "manifest.json"
    if write:
        path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    if json.loads(path.read_bytes()) != result:
        raise ValueError(f"Manifest disagrees with g3, raw JSON or rendered pixels: {path}")
    return summary


def build(project=Path(".")):
    """Publish once. Never replace a previous dataset or mask directory."""
    output = project / OUTPUT
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use --verify to replay the conversion.")
    with tempfile.TemporaryDirectory(prefix=".lf2-", dir=output.parent) as temp:
        stage = Path(temp) / "masks"
        summary = _process(project, stage, True)
        stage.rename(output)
    return summary


def verify(project=Path(".")):
    return _process(project, project / OUTPUT, False)


def lane_index(data_dir, lane_root, filenames):
    """Bind an opt-in loader to a complete, split-matched LF2 overlay."""
    data_dir, lane_root = Path(data_dir), Path(lane_root)
    parent_hash, selected = inventory(data_dir.parent)
    index = json.loads((lane_root / "manifest.json").read_bytes())
    if index["policy"] != POLICY or index["g3_manifest_sha256"] != parent_hash:
        raise ValueError("Lane policy or parent g3 manifest mismatch")
    records = index["masks"]
    keys = [(r["split"], r["name"]) for r in records]
    if keys != [(r["split"], r["name"]) for r in selected]:
        raise ValueError("Lane overlay differs from g3 split membership")
    _check_files(lane_root, records)
    split = data_dir.name
    result = {r["name"]: (lane_root / split / "masks_lanes" / r["name"], r["mask_sha256"])
              for r in records if r["split"] == split}
    if split not in SPLITS or set(result) != {f for f in filenames if f.startswith("bdd100k_")}:
        raise ValueError("Expected the matching g3 train or val image set")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Replay from JSON without writing any files")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(verify() if args.verify else build(), indent=2))

