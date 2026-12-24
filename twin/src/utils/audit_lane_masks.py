"""LF3. Audit saved LF2 masks against source annotations and image evidence from project/."""
import csv
import json
from collections import Counter
from pathlib import Path
from multiprocessing import get_context
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

if __package__:
    from .lane_raster import render_label
    from .prepare_lane_masks import LABELS, OUTPUT, ROOT, digest, inventory, lane_index, read
else:
    from lane_raster import render_label
    from prepare_lane_masks import LABELS, OUTPUT, ROOT, digest, inventory, lane_index, read

OUT = Path("outputs/lf3_lane_audit")
STEP = 0.1
HEIGHT, WIDTH = 360, 640


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sample_path(points):
    """Independent de Casteljau evaluation. Bound arc length between samples by STEP."""
    xy = np.array([p[:2] for p in points], float) / 2
    codes = "".join(p[2] for p in points)
    pieces = [xy[:1]]
    i = 0
    while i < len(xy) - 1:
        degree = 3 if codes.startswith("CCC", i) else 1
        require(degree == 3 or codes[i] == "L", codes)
        v = xy[i:i+degree+1]
        require(len(v) == degree + 1, codes)
        speed = degree * np.linalg.norm(np.diff(v, axis=0), axis=1).max()
        n = max(1, int(np.ceil(speed / STEP)))
        t = (np.arange(1, n+1) / n)[:, None, None]
        work = v[None, :, :]
        for _ in range(degree):
            work = (1-t)*work[:, :-1] + t*work[:, 1:]
        pieces.append(work[:, 0])
        i += degree
    require(codes[-1] == "L", codes)
    return np.vstack(pieces)


def envelope(path, mask):
    """Check the interior and exterior of the ideal stroke, independent of LF2's subdivision."""
    x, y = np.floor(path).astype(int).T
    inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    in_frame = int(inside.sum())
    uncovered = in_frame - int(mask[y[inside], x[inside]].sum())
    seeds = np.zeros_like(mask)
    seeds[y.clip(0, HEIGHT-1), x.clip(0, WIDTH-1)] = 1
    # A pixel centre within a unit radius has to be in this neighbourhood.
    iy, ix = np.nonzero(cv.dilate(seeds, None) | mask)
    centres = np.column_stack([ix, iy]) + 0.5
    distance = cKDTree(path).query(centres)[0]
    hit = mask[iy, ix].astype(bool)
    # LF2 allows 0.05 px chord error. Nearest reference sample adds at most 0.05 px.
    missing = int(((distance < 0.95 - 1e-8) & ~hit).sum())
    extra = int(((distance > 1.10 + 1e-8) & hit).sum())
    return dict(samples=in_frame, outside=len(path)-in_frame, uncovered=uncovered,
                missing=missing, extra=extra, max_distance=float(distance[hit].max(initial=0)))


def normals(path, mask):
    """Integrate isolated binary cross-sections every 2 px, avoiding caps and the frame edge."""
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    length = float(lengths[-1])
    positions = np.arange(2., length-2., 2.)
    def interpolate(s):
        return np.stack([np.interp(s, lengths, column) for column in path.T], axis=1)
    xy = interpolate(positions)
    tangent = interpolate(positions + 0.5) - interpolate(positions - 0.5)
    norm = np.linalg.norm(tangent, axis=1)
    valid = (norm > 0.01) & (xy >= 3).all(1) & (xy < (WIDTH-3, HEIGHT-3)).all(1)
    xy = xy[valid]
    unit = tangent[valid] / norm[valid, None]
    normal = unit[:, ::-1] * [-1., 1.]
    # 32 midpoint samples per px on a 5 px transect.
    grid = xy[:, None] + normal[:, None] * ((np.arange(160) + 0.5)/32 - 2.5)[None, :, None]
    x, y = np.floor(grid).astype(int).transpose(2, 0, 1)
    widths = mask[y, x].sum(axis=1) / 32
    return dict(length=length, probes=len(widths), width_sum=float(widths.sum()),
                width_mean=float(widths.mean()) if len(widths) else None,
                zero_width=int((widths == 0).sum()),
                below_1_5=int((widths < 1.5).sum()), above_2_5=int((widths > 2.5).sum()))


def image_support(image, mask):
    """Paired image-gradient control, equal valid pixels for every integer translation."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=1/8)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=1/8)
    # Sobel derivatives are exact multiples of 1/8. Avoid alignment-dependent
    # rounding in OpenCV's vectorized magnitude on repeated runs.
    grad = np.sqrt(dx*dx + dy*dy)
    y, x = np.nonzero(mask[11:-11, 11:-11])
    x += 11
    y += 11
    sums = {"support_pixels": len(x)}
    for i, j in SHIFTS:
        sums[f"grad_{i}_{j}"] = float(grad[y+j, x+i].sum(dtype=float))
    return sums


SHIFTS = [(i, j) for i in range(-2, 3) for j in range(-2, 3)] + [
    (-10, 0), (10, 0), (0, -10), (0, 10)]


def runs(mask):
    lengths = []
    for a in [mask, mask.T]:
        rows = np.pad(a, ((0, 0), (1, 1)))
        x = np.nonzero(rows[:, 1:] != rows[:, :-1])[1]
        lengths.append(x[1::2] - x[::2])
    return float(np.median(np.concatenate(lengths))) if mask.any() else None


def isolated(label, obj):
    frame = dict(label["frames"][0], objects=[obj])
    return render_label(dict(label, frames=[frame]), label["name"])[0] // 255


def inspect(row, entry):
    split, name = row["split"], row["name"]
    source = LABELS / split / (Path(row["sources"][0]).stem + ".json")
    raw = source.read_bytes()
    require(source.as_posix() == entry["source"] and digest(raw) == entry["json_sha256"], name)
    label = json.loads(raw)
    require("bdd100k_" + label["name"] + ".png" == name, name)
    mask = read(OUTPUT / split / "masks_lanes" / name)
    require(mask.shape == (HEIGHT, WIDTH) and mask.dtype == np.uint8 and
            digest(mask) == entry["mask_sha256"] and not cv.countNonZero(cv.inRange(mask, 1, 254)), name)
    mask = mask // 255
    image = read(ROOT / split / "images" / name)
    old = read(ROOT / split / "masks_lanes" / name)
    require(digest(image) == row["sha256"][0] and digest(old) == row["sha256"][2], name)
    old = old // 255
    n, components, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    count = np.zeros_like(mask, dtype=np.uint16)
    paths = []
    for obj in label["frames"][0]["objects"]:
        if not obj["category"].startswith("lane/"):
            continue
        path = sample_path(obj["poly2d"])
        stroke = isolated(label, obj)
        count += stroke
        path_comps = cv.connectedComponents(stroke, connectivity=8)[0] - 1
        labels = np.unique(components[stroke > 0])
        paths.append(dict(split=split, name=name, object_id=obj["id"], category=obj["category"][5:],
                          curve=int(any(p[2] == "C" for p in obj["poly2d"])), direction=obj["attributes"]["direction"],
                          style=obj["attributes"]["style"],
                          pixels=cv.countNonZero(stroke), components=path_comps,
                          component=int(labels[0]) if len(labels) == 1 else -1,
                          **envelope(path, stroke), **normals(path, stroke)))
    require(np.array_equal(count > 0, mask), "Object union mismatch: " + name)
    members = Counter(p["component"] for p in paths if p["component"] > 0)
    for p in paths:
        p["paths_in_component"] = members[p["component"]]
    kernel = np.ones((7, 7), np.uint8)
    frame = dict(split=split, name=name, objects=len(paths), pixels=cv.countNonZero(mask),
                 legacy_pixels=cv.countNonZero(old), median_run=runs(mask), legacy_run=runs(old),
                 components=n-1, legacy_components=cv.connectedComponents(old, connectivity=8)[0]-1,
                 tiny_components=int((stats[1:, cv.CC_STAT_AREA] < 10).sum()),
                 shared_components=sum(v > 1 for v in members.values()),
                 overlap_pixels=int((count > 1).sum()),
                 near_legacy=cv.countNonZero(mask & cv.dilate(old, kernel)),
                 legacy_near_new=cv.countNonZero(old & cv.dilate(mask, kernel)),
                 **image_support(image, mask))
    return frame, paths


def worker(pair):
    cv.setNumThreads(1)
    return inspect(*pair)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def review_candidates(frames):
    """Triage for human review only. These signals never mark a rendering failure."""
    for row in frames:
        pixels = row["pixels"]
        reasons = []
        fraction = lift = None
        if not pixels:
            reasons.append("empty")
        else:
            fraction = row["near_legacy"] / pixels
            if fraction < 0.5:
                reasons.append("low_legacy_agreement")
            if row["support_pixels"]:
                control = sum(row[f"grad_{x}_{y}"] for x, y in SHIFTS if abs(x)+abs(y) == 10) / 4
                lift = (row["grad_0_0"] - control) / row["support_pixels"]
                if lift <= 0:
                    reasons.append("weak_image_edges")
            else:
                reasons.append("border_only")
        if reasons:
            yield dict(split=row["split"], name=row["name"], reasons="|".join(reasons),
                       pixels=pixels, nearby_legacy_fraction=fraction, gradient_lift=lift)


def check_previous(dest, stage, summary):
    """Require exact provenance and geometry, allowing float32 noise only in gradients."""
    previous = json.loads((dest / "summary.json").read_bytes())
    for name in ("frames.csv", "paths.csv"):
        require(digest((dest / name).read_bytes()) == previous[name], f"Changed {dest / name}")
    require(previous == dict(summary, **{"frames.csv": previous["frames.csv"]}),
            "Manifest or path measurements changed")
    largest = 0.
    with (dest / "frames.csv").open() as old, (stage / "frames.csv").open() as new:
        for a, b in zip(csv.DictReader(old), csv.DictReader(new), strict=True):
            require(a.keys() == b.keys(), "Frame fields changed")
            for key in a:
                if key.startswith("grad_"):
                    diff = abs(float(a[key]) - float(b[key])) / max(1, int(b["support_pixels"]))
                    require(diff <= 1e-6, f"Image support changed for {b['name']} at {key}")
                    largest = max(largest, diff)
                else:
                    require(a[key] == b[key], f"Changed {key} for {b['name']}")
    print("Maximum change in mean gradient:", largest)


def audit(dest=OUT):
    parent, selected = inventory(ROOT)
    data = (OUTPUT / "manifest.json").read_bytes()
    for split in ("train", "val"):
        lane_index(ROOT / split, OUTPUT, [p.name for p in (ROOT / split / "images").iterdir()])
    entries = json.loads(data)["masks"]
    frames, strokes = [], []
    with get_context("spawn").Pool(3) as pool:
        pairs = zip(selected, entries, strict=True)
        results = pool.imap(worker, pairs, chunksize=8)
        for frame, paths in tqdm(results, total=len(selected), mininterval=15):
            frames.append(frame)
            strokes.extend(paths)

    require(digest((ROOT / "manifest.json").read_bytes()) == parent and
            (OUTPUT / "manifest.json").read_bytes() == data, "Manifest changed during audit")
    problems = [p for p in strokes if p["components"] != 1 or p["missing"] or p["extra"]
                or p["uncovered"] or p["zero_width"]]
    summary = dict(g3_manifest_sha256=parent, lane_manifest_sha256=digest(data),
                   frames=len(frames), paths=len(strokes), flagged_paths=len(problems))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".lf3-") as folder:
        stage = Path(folder) / "results"
        stage.mkdir()
        write_csv(stage / "frames.csv", frames)
        write_csv(stage / "paths.csv", strokes)
        for name in ("frames.csv", "paths.csv"):
            summary[name] = digest((stage / name).read_bytes())
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if dest.exists():
            check_previous(dest, stage, summary)
            summary = json.loads((dest / "summary.json").read_bytes())
        else:
            stage.rename(dest)
        candidates = list(review_candidates(frames))
        if candidates:
            review = Path(folder) / "review.csv"
            write_csv(review, candidates)
            target = dest / review.name
            if target.exists():
                require(target.read_bytes() == review.read_bytes(), f"Previous review differs in {dest}")
            else:
                review.rename(target)
            print("Images for source review:", len(candidates))
    print(json.dumps(summary, indent=2))
    require(not problems, f"Inspect {len(problems)} flagged paths in {dest}")


if __name__ == "__main__":
    audit()

