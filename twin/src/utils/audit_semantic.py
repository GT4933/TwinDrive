"""Compare BDD semantic road with the actual g3 road target. Run from project/."""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .split_data import ROOT, SIZE, read
else:
    from split_data import ROOT, SIZE, read

OUT = Path("outputs/semantic_audit")
PIXELS = SIZE[0] * SIZE[1]
KERNEL = np.ones((5, 5), np.uint8)


def ratio(n, d):
    return n / d if d else None


def compare(ids, target, official):
    """Ignore void everywhere in the paired comparison, including the IoU union."""
    valid = ids != 255
    road = ids == 0
    drive = target == 255
    extra = road & ~drive
    missed = drive & valid & ~road
    overlap = np.count_nonzero(road & drive)
    union = np.count_nonzero(road | (drive & valid))
    # Pixels beyond the 2-pixel band on either side of the drivable contour.
    far_extra = extra & (cv2.dilate(target, KERNEL) == 0)
    far_missed = missed & (cv2.erode(target, KERNEL) == 255)
    off = official > 0
    counts = dict(
        valid=np.count_nonzero(valid), void_on_drive=np.count_nonzero(drive & ~valid),
        both=overlap, road_only=np.count_nonzero(extra), drive_only=np.count_nonzero(missed),
        neither=np.count_nonzero(valid & ~road & ~drive),
        road_only_official_background=np.count_nonzero(extra & ~off),
        drive_only_semantic_id1=np.count_nonzero(missed & (ids == 1)),
        drive_only_semantic_id10=np.count_nonzero(missed & (ids == 10)),
        drive_only_official_drivable=np.count_nonzero(missed & off),
        far_road_only=np.count_nonzero(far_extra), far_drive_only=np.count_nonzero(far_missed),
        official_intersection=np.count_nonzero(road & off),
        official_union=np.count_nonzero(road | (off & valid)),
        target_official_intersection=np.count_nonzero(drive & off),
        target_official_union=np.count_nonzero(drive | off),
    )
    for cls, label in [(1, "direct"), (2, "alternative")]:
        region = (official == cls) & valid
        counts[label] = np.count_nonzero(region)
        counts[label + "_road"] = np.count_nonzero(region & road)
    return {k: int(v) for k, v in counts.items()}, ratio(int(overlap), int(union))


def review_flags(ids):
    # Review heuristic only. A camera can legitimately face a sidewalk or the sky.
    h, w = ids.shape
    region = ids[3*h//5:17*h//20, w//4:3*w//4]
    flags = []
    if not np.any(ids == 0):
        flags.append("no_road")
    for cls, name in [(1, "sidewalk"), (10, "sky")]:
        if np.count_nonzero(region == cls) > region.size / 2:
            flags.append("lower_center_" + name)
    return flags


def measure(pair):
    row, label = pair
    split = row["split"]
    stem = Path(row["sources"][0]).stem
    target = read(ROOT / split / "masks_drivable" / row["name"])
    if (target.shape != SIZE[::-1] or target.dtype != np.uint8 or
            hashlib.sha256(target).hexdigest() != row["sha256"][1]):
        raise ValueError(f"Invalid or changed processed target: {stem}")
    ids = read(label)
    if ids.ndim != 2 or ids.dtype != np.uint8 or np.any((ids > 18) & (ids != 255)):
        raise ValueError(f"Invalid semantic train IDs: {label}")
    scaled = cv2.resize(ids, SIZE, interpolation=cv2.INTER_NEAREST)
    flags = review_flags(scaled) if split == "train" else []
    if row["domain"] == "semantic":
        if not (np.array_equal(target == 255, scaled == 0) and
                np.array_equal(target == 128, scaled == 255) and
                np.all((target == 0) | (target == 128) | (target == 255))):
            raise ValueError(f"Semantic target disagrees with raw IDs: {stem}")
        return split, stem, flags, (np.count_nonzero(target == 255), np.count_nonzero(target != 128))
    official = read(Path(row["sources"][3]))
    native = read(Path(row["sources"][1]), cv2.IMREAD_GRAYSCALE)
    if (ids.shape != official.shape or ids.shape != native.shape or np.any(official > 2) or
            not np.array_equal(cv2.resize(native, SIZE, interpolation=cv2.INTER_NEAREST) > 0, target == 255) or
            np.any((target != 0) & (target != 255))):
        raise ValueError(f"Invalid raw labels or nonbinary g3 target: {stem}")
    official = cv2.resize(official, SIZE, interpolation=cv2.INTER_NEAREST)
    counts, iou = compare(scaled, target, official)
    counts.update(native_both=int(np.count_nonzero((ids == 0) & (native > 0))),
                  native_union=int(np.count_nonzero(((ids == 0) | (native > 0)) & (ids != 255))),
                  native_valid=int(np.count_nonzero(ids != 255)))
    return split, stem, flags, (counts, iou)


def summarize(pairs):
    total = Counter()
    for counts, _ in pairs:
        total.update(counts)
    both, extra, missed = (total[k] for k in ("both", "road_only", "drive_only"))
    errors = extra + missed
    valid = total["valid"]
    assert both + errors + total["neither"] == valid
    scores = [v for _, v in pairs if v is not None]
    low_coverage = [c for c, _ in pairs if c["drive_only"] > c["both"]]
    return dict(
        frames=len(pairs), pixels=dict(total), void_fraction=1 - valid / (len(pairs) * PIXELS),
        disagreement=ratio(errors, valid), road_iou=ratio(both, both + errors),
        native_iou=ratio(total["native_both"], total["native_union"]),
        native_disagreement=ratio(total["native_union"] - total["native_both"], total["native_valid"]),
        precision=ratio(both, both + extra), recall=ratio(both, both + missed),
        share_road_only=ratio(extra, errors),
        road_only_confirmed_by_official=ratio(total["road_only_official_background"], extra),
        share_drive_only_id1=ratio(total["drive_only_semantic_id1"], missed),
        share_drive_only_id10=ratio(total["drive_only_semantic_id10"], missed),
        frames_missing_over_half_drivable=len(low_coverage),
        share_misses_in_those_frames=ratio(sum(c["drive_only"] for c in low_coverage), missed),
        share_beyond_2px=ratio(total["far_road_only"] + total["far_drive_only"], errors),
        official_road_iou=ratio(total["official_intersection"], total["official_union"]),
        target_vs_official_iou_all_pixels=ratio(total["target_official_intersection"],
                                                 total["target_official_union"]),
        direct_coverage=ratio(total["direct_road"], total["direct"]),
        alternative_coverage=ratio(total["alternative_road"], total["alternative"]),
        both_empty=len(pairs) - len(scores),
        zero_overlap_nonempty=scores.count(0),
        road_without_drive=sum(c["road_only"] > 0 and c["both"] + c["drive_only"] == 0 for c, _ in pairs),
        drive_without_road=sum(c["drive_only"] > 0 and c["both"] + c["road_only"] == 0 for c, _ in pairs),
        mean_frame_iou=float(np.mean(scores)) if scores else None,
        frame_iou_percentiles={str(p): float(np.percentile(scores, p)) for p in (10, 50, 90)} if scores else {},
        frames_iou_below_half=sum(v < 0.5 for v in scores),
    )


def main():
    cv2.setNumThreads(1)
    manifest = (ROOT / "manifest.json").read_bytes()
    labels = {}
    for file in sorted(Path("data/raw/bdd100k_seg_maps/labels").glob("*/*_train_id.png")):
        key = file.name.removesuffix("_train_id.png")
        if key in labels:
            raise ValueError(f"Ambiguous semantic ID: {key}")
        labels[key] = file
    jobs, seen = [], set()
    for row in json.loads(manifest):
        if row["domain"] not in ("bdd", "semantic"):
            continue
        key = Path(row["sources"][0]).stem
        if key in seen:
            raise ValueError(f"Repeated BDD sample: {key}")
        seen.add(key)
        if key not in labels:
            raise ValueError(f"No semantic annotation for {key}")
        if labels[key].parent.name != Path(row["sources"][0]).parent.name:
            raise ValueError(f"Semantic mask and source image partition mismatch: {key}")
        jobs.append((row, labels[key]))
    records, profiles, review = [], {}, []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, ((row, label), (split, stem, flags, result)) in enumerate(zip(jobs, pool.map(measure, jobs)), 1):
            if flags:
                review.append((row["domain"], stem, "|".join(flags), row["sources"][0], label.as_posix()))
            if row["domain"] == "bdd":
                counts, iou = result
                records.append((split, stem, label.parent.name, counts, iou))
                road, valid = counts["both"] + counts["road_only"], counts["valid"]
            else:
                road, valid = result
            profiles.setdefault(row["domain"] + "_" + split, []).append((road, valid))
            if index % 1000 == 0:
                print(f"Checked {index}/{len(jobs)}", flush=True)
    report = dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(), size=SIZE,
                  semantic_source_splits=dict(Counter(r[2] for r in records)))
    report["review_train_only"] = dict(Counter(r[0] for r in review))
    for split in ("train", "val", "pooled"):
        report[split] = summarize([(c, iou) for s, _, _, c, iou in records if split in (s, "pooled")])
    report["profiles"] = {}
    for name, values in profiles.items():
        road, valid = np.array(values).T
        report["profiles"][name] = dict(frames=len(values), empty_road=int((road == 0).sum()),
                                        void_fraction=1 - float(valid.mean()) / PIXELS,
                                        road_fraction_valid=float(road.sum() / valid.sum()))
    summary = json.dumps(report, indent=2, allow_nan=False)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "review_train.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "id", "review_reasons", "image", "semantic_mask"])
        writer.writerows(review)
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["g3_split", "id", "semantic_source_split", "iou", *records[0][3]])
        for s, key, src, counts, iou in records:
            writer.writerow([s, key, src, iou, *counts.values()])
    (OUT / "summary.json").write_text(summary, encoding="utf-8")
    print(f"Compared {len(records)} shared frames. Results in {OUT}")


if __name__ == "__main__":
    main()
