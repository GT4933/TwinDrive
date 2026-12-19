"""Audit saved IDD lane masks in g3. No teacher, model, or training run is required."""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .make_yolop_lanes import label_image, shape_filter
    from .split_data import ROOT, SIZE, YOLOP, read
else:
    from make_yolop_lanes import label_image, shape_filter
    from split_data import ROOT, SIZE, YOLOP, read

TRAIN = ROOT / "train"
OUT = Path("outputs/yolop_audit")
EROSION = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect(row):
    name = row["name"]
    image, road = (read(TRAIN / folder / name) for folder in ("images", "masks_drivable"))
    if [digest(image), digest(road)] != row["sha256"][:2]:
        raise ValueError(f"Image or road mask mismatch: {name}")
    data = (TRAIN / YOLOP / name).read_bytes()
    mask = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if (mask is None or mask.shape != SIZE[::-1] or mask.dtype != np.uint8 or
            np.any((mask != 0) & (mask != 128) & (mask != 255))):
        raise ValueError(f"Invalid IDD lane mask: {name}")
    positive = mask == 255
    n = int(positive.sum())
    active = bool(np.any((mask != 128) & (road != 128)))
    binary = positive.astype(np.uint8) * 255
    count = cv2.connectedComponents(binary, connectivity=8)[0] - 1
    inside = cv2.erode((road == 255).astype(np.uint8), EROSION)
    outside = int((positive & (inside == 0)).sum())
    # Local evidence of bright ridges. This signal is correlated with the teacher,
    # and cannot measure precision or confirm that an unpainted lane is wrong.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ridges = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((5, 19), np.uint8))
    near = cv2.dilate(ridges, np.ones((7, 7), np.uint8)) > 25
    supported = int((near & positive).sum())
    # Replay only the project's deterministic OpenCV branch for comparison.
    paint, status = label_image(image, road)
    paint_positive = paint == 255
    paint_uncovered = paint_positive & (cv2.dilate(binary, np.ones((7, 7), np.uint8)) == 0)
    flags = []
    if active and not (120 < n <= 6000 and 1 <= count <= 8):
        flags.append("size_or_count")
    if outside:
        flags.append("outside_eroded_road")
    if active and not np.array_equal(shape_filter(binary), binary):
        flags.append("shape")
    if active and np.any(mask == 128):
        flags.append("partial_ignore")
    if not active and not np.all(mask == 128):
        flags.append("inactive_nonempty")
    return dict(name=name, sequence=Path(row["sources"][0]).parent.name,
                status="active" if active else "ignored", lane_px=n,
                background_used=int(((mask == 0) & (road != 128)).sum()),
                positive_on_void=int((positive & (road == 128)).sum()),
                positive_off_road=int((positive & (road != 255)).sum()),
                outside_eroded_road=outside, components=count, road_px=int((road == 255).sum()),
                lane_fraction_road=n / max(1, int((road == 255).sum())),
                ridge_support=supported / n if n else None,
                paint_status=status, paint_px=int(paint_positive.sum()),
                paint_uncovered=int(paint_uncovered.sum()),
                flags="|".join(flags), sha256=digest(data))


def describe(values):
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    np.percentile(values, [0, 10, 50, 90, 100]).tolist()))


def review_sample(active, ignored):
    # Fixed hash ordering avoids picking only the best or most striking scenes.
    def order(r):
        return digest(("g3-review-v1/" + r["name"]).encode())
    review = sorted(active, key=order)[:72] + sorted(ignored, key=order)[:24]
    for i, row in enumerate(review, 1):
        row["review_number"] = i
    for start in range(0, len(review), 12):
        page = Image.new("RGB", (1296, 1224), "#122030")
        draw = ImageDraw.Draw(page)
        for j, row in enumerate(review[start:start+12]):
            x, y = j % 2 * 648, j // 2 * 204
            name = row["name"]
            rgb = read(TRAIN / "images" / name)[:, :, ::-1].copy()
            lane = read(TRAIN / YOLOP / name) == 255
            left = Image.fromarray(rgb).resize((320, 180))
            if row["status"] == "active":
                rgb[lane] = [30, 255, 90]
                right = Image.fromarray(rgb).resize((320, 180))
                caption = f"{row['lane_px']} px / {row['components']} components"
            else:
                right = left
                caption = "ALL IGNORE"
            draw.text((x+2, y+4), f"{start+j+1:03}   {name}   {caption}", fill="white")
            page.paste(left, (x, y+22))
            page.paste(right, (x+321, y+22))
        page.save(OUT / f"review_{start+1:03}.jpg", quality=95, subsampling=0)
    return len({r["sequence"] for r in review[:72]}), len({r["sequence"] for r in review[72:]})


def main():
    cv2.setNumThreads(1)
    data = (ROOT / "manifest.json").read_bytes()
    manifest = json.loads(data)
    train = [r for r in manifest if r["split"] == "train" and r["domain"] == "idd"]
    files = sorted((TRAIN / YOLOP).iterdir())
    if len(train) != len(files) or set(f.name for f in files) != {r["name"] for r in train}:
        raise ValueError("IDD training and YOLOP file sets disagree")
    if any((ROOT / split / YOLOP).exists() for split in ("val", "val_semantic")):
        raise ValueError("Validation contains YOLOP pseudo-labels")
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(inspect, train))
    active = [r for r in rows if r["status"] == "active"]
    ignored = [r for r in rows if r["status"] == "ignored"]
    OUT.mkdir(parents=True, exist_ok=True)
    sampled_sequences = review_sample(active, ignored)
    seqs = Counter(r["sequence"] for r in rows)
    seq_active = Counter(r["sequence"] for r in active)
    report = dict(manifest_sha256=digest(data), files=len(files), active=len(active), ignored=len(ignored),
                  mask_set_sha256=digest(json.dumps(sorted((r["name"], r["sha256"]) for r in rows)).encode()),
                  sequences=len(seqs), active_sequences=len(seq_active),
                  all_active_sequences=sum(n == seq_active[s] for s, n in seqs.items()),
                  sampled_sequences=sampled_sequences,
                  structural_flags=sum(bool(r["flags"]) for r in rows),
                  totals={k: sum(r[k] for r in rows) for k in
                          ("lane_px", "background_used", "positive_on_void", "positive_off_road", "outside_eroded_road")},
                  active_distributions={k: describe([r[k] for r in active if r[k] is not None])
                                        for k in ("lane_px", "components", "lane_fraction_road", "ridge_support")},
                  paint_only={status: dict(Counter(r["paint_status"] for r in subset))
                              for status, subset in (("active", active), ("ignored", ignored))})
    with (OUT / "per_image.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [k for k in rows[0] if k != "review_number"] + ["review_number"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
