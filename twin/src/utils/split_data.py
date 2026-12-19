"""Define sample identity, split membership and pixel conversion in one place."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

ROOT = Path("data/processed/g3")
SPLITS = ("train", "val")
SEMANTIC_VAL = "val_semantic"
SEMANTIC_PREFIX = "bdd_semantic_"
REVIEW_FILE = Path(__file__).with_name("semantic_exclude_train.txt")
REVIEW_EXCLUDED = "review_excluded"
FOLDERS = ("images", "masks_drivable", "masks_lanes", "masks_ego")
YOLOP = "masks_lanes_pseudo_yolop"
SIZE = (640, 360)


@dataclass(frozen=True)
class Sample:
    split: str
    name: str
    image: Path
    road: Path
    lane: Path | None = None
    ego: Path | None = None

    @property
    def domain(self):
        if self.name.startswith(SEMANTIC_PREFIX):
            return "semantic"
        return "idd" if self.lane is None else "bdd"

    @property
    def identity(self):
        # The same BDD frame can have different labels and output filenames.
        return self.name.casefold() if self.domain == "idd" else self.image.stem.casefold()

    @property
    def group_key(self):
        return ("idd" if self.domain == "idd" else "bdd", self.group.casefold())

    @property
    def group(self):
        return self.image.parent.name if self.domain == "idd" else self.image.stem.split("-")[0]

    def sources(self):
        return [p.as_posix() for p in (self.image, self.road, self.lane, self.ego) if p is not None]


def _images(folder):
    files = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            if p.stem in files:
                raise ValueError(f"Duplicate image ID in {folder}: {p.stem}")
            files[p.stem] = p
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


def _bdd(project):
    raw = project / "data/raw"
    full = (project / "datasets/100k").is_dir()
    labels = project / "datasets" if full else raw
    ids = raw / "bdd100k_drivable_maps/labels"
    # The 10k image partition is for another task. Only its training pool is
    # used. Assign membership by the official 100k road/lane annotation split.
    if not full:
        pool = _images(raw / "bdd100k_images_10k/10k/train")
    for split in SPLITS:
        road = labels / "bdd_seg_gt" / split
        lane = labels / "bdd_lane_gt" / split
        if full:
            pool = _images(labels / "100k" / split)
        else:
            available = {p.name.removesuffix("_drivable_id.png")
                         for p in (ids / split).glob("*_drivable_id.png")}
            for folder in (road, lane):
                if not folder.is_dir():
                    raise FileNotFoundError(folder)
                other = {p.stem for p in folder.glob("*.png")}
                mismatch = (available ^ other).intersection(pool)
                if mismatch:
                    raise ValueError(f"Incomplete BDD labels in {split}, {folder}: {sorted(mismatch)[:3]}")
        for key, image in pool.items():
            if not full and key not in available:
                continue
            yield Sample(split, f"bdd100k_{key}.png", image, road / f"{key}.png",
                         lane / f"{key}.png", ids / split / f"{key}_drivable_id.png")


def reviewed_exclusions():
    """Exact training filenames from the g3 semantic annotation review."""
    names = REVIEW_FILE.read_text(encoding="utf-8-sig").splitlines()
    pattern = re.compile(SEMANTIC_PREFIX + r"[0-9a-f]{8}-[0-9a-f]{8}\.png")
    if not names or len(set(names)) != len(names) or any(not pattern.fullmatch(n) for n in names):
        raise ValueError(f"Invalid or duplicate semantic exclusion in {REVIEW_FILE}")
    return set(names)


def _semantic(project, paired, audit):
    raw = project / "data/raw"
    base = raw / "bdd100k_seg_maps"
    if not base.exists():
        return
    excluded = reviewed_exclusions()
    reserved = {s.identity: s for s in paired}
    groups = {s.group_key: s.split for s in paired}
    candidates = []
    seen = set()
    for split in SPLITS:
        pool = _images(raw / "bdd100k_images_10k/10k" / split)
        masks = base / "labels" / split
        expected = {f"{key}_train_id.png" for key in pool}
        actual = {p.name for p in masks.glob("*.png")}
        if expected != actual:
            raise ValueError(f"Incomplete semantic labels in {split}: {sorted(expected ^ actual)[:3]}")
        for key, image in pool.items():
            if key.casefold() in seen:
                raise ValueError(f"Duplicate semantic image ID: {key}")
            seen.add(key.casefold())
            candidates.append(Sample("train" if split == "train" else SEMANTIC_VAL,
                                     f"{SEMANTIC_PREFIX}{key}.png", image, masks / f"{key}_train_id.png"))

    def inspect(s):
        data = s.image.read_bytes()
        with Image.open(BytesIO(data)) as image, Image.open(s.road) as mask:
            return hashlib.sha256(data).digest(), image.size == mask.size

    # Reserve existing multi-task samples first, then the semantic training
    # pool. Never move a held-out example into training to resolve a conflict.
    candidates.sort(key=lambda s: s.identity not in reserved)
    used = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for s, (digest, aligned) in zip(candidates, pool.map(inspect, candidates)):
            key = s.image.stem
            if s.identity in reserved:
                audit[key] = "existing_" + reserved[s.identity].split
                used[digest] = key
                continue
            split = "train" if s.split == "train" else "val"
            if not aligned:
                audit[key] = "dimension_mismatch"
            elif digest in used:
                audit[key] = "duplicate_of_" + used[digest]
            elif groups.get(s.group_key, split) != split:
                audit[key] = "group_conflict"
            else:
                groups[s.group_key] = split
                used[digest] = key
                # Reserve the group and digest even when withholding its label.
                # Otherwise a duplicate or previously blocked validation frame can enter g3.
                if s.split == "train" and s.name in excluded:
                    audit[key] = REVIEW_EXCLUDED
                    continue
                audit[key] = s.split
                yield s


def _idd(project):
    base = project / "data/raw/idd20k_lite"
    for split in SPLITS:
        images = base / "leftImg8bit" / split
        masks = base / "gtFine" / split
        for image in sorted(images.glob("*/*_image.jpg")):
            seq = image.parent.name
            key = image.name.removesuffix("_image.jpg")
            road = masks / seq / f"{key}_label.png"
            yield Sample(split, f"idd_lite_{seq}_{key}.png", image, road)


def check_membership(samples):
    names, groups = set(), {}
    counts = Counter()
    for s in samples:
        if s.split not in (("train", SEMANTIC_VAL) if s.domain == "semantic" else SPLITS):
            raise ValueError(f"Unexpected split for {s.name}: {s.split}")
        if s.identity in names:
            raise ValueError(f"Duplicate sample ID: {s.name}")
        names.add(s.identity)
        side = "train" if s.split == "train" else "val"
        if groups.setdefault(s.group_key, side) != side:
            raise ValueError(f"Sequence in both splits: {s.domain} {s.group}")
        counts[s.split, s.domain] += 1
    for split in SPLITS:
        for domain in ("bdd", "idd"):
            if not counts[split, domain]:
                raise ValueError(f"No matched {domain} samples in {split}. Check raw inputs.")
    return counts


def catalog(project=Path("."), audit=None):
    paired = list(_bdd(project))
    samples = [*paired, *_idd(project), *_semantic(project, paired, audit if audit is not None else {})]
    check_membership(samples)
    return samples


def read(path, mode=cv2.IMREAD_UNCHANGED):
    array = cv2.imread(str(path), mode)
    if array is None:
        raise ValueError(f"Missing or unreadable file: {path}")
    return array


def render(s):
    image = read(s.image, cv2.IMREAD_COLOR)

    def binary(path, cls=None):
        raw = read(path, cv2.IMREAD_GRAYSCALE)
        if raw.shape != image.shape[:2]:
            raise ValueError(f"Mask/image dimensions disagree: {path} and {s.image}")
        resized = cv2.resize(raw, SIZE, interpolation=cv2.INTER_NEAREST)
        return ((resized > 0) if cls is None else (resized == cls)).astype(np.uint8) * 255

    if s.domain in ("semantic", "idd"):
        # Both taxonomies use class 0 for road and 255 for void.
        max_id = 6 if s.domain == "idd" else 18
        raw = read(s.road)
        if raw.shape != image.shape[:2] or raw.dtype != np.uint8 or np.any((raw > max_id) & (raw != 255)):
            raise ValueError(f"Invalid {s.domain} train IDs or dimensions: {s.road}")
        ids = cv2.resize(raw, SIZE, interpolation=cv2.INTER_NEAREST)
        # Binary disk convention with a third value reserved for unlabeled pixels.
        road = np.where(ids == 255, 128, np.where(ids == 0, 255, 0)).astype(np.uint8)
        if np.all(road == 128):
            raise ValueError(f"All {s.domain} pixels ignored: {s.road}")
        lane = ego = np.zeros_like(road)
    else:
        road, lane, ego = binary(s.road), binary(s.lane), binary(s.ego, 1)
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_LINEAR), road, lane, ego
