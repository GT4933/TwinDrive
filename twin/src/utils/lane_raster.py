"""LF2: render BDD's legacy per-image JSON paths as two-pixel strokes."""
import math

import numpy as np

if __package__:
    from .split_data import SIZE
else:
    from split_data import SIZE

CATEGORIES = ("crosswalk", "road curb", "single white", "single yellow", "single other",
              "double white", "double yellow", "double other")
SOURCE_SIZE = (1280, 720)
WIDTH = 2.0
CURVE_ERROR = 0.05  # output pixels
POLICY = {
    "version": "g3_lane_v1", "size": list(SIZE), "source_size": list(SOURCE_SIZE),
    "width_px": WIDTH, "curve_error_px": CURVE_ERROR, "categories": list(CATEGORIES),
    "geometry": "independent open paths, round caps, pixel-centre distance",
}


def segments(points):
    """Legacy codes describe outgoing segments. CCC consumes two controls and one end."""
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("Expected a lane path of at least two vertices")
    vertices, codes = [], []
    for x, y, code in points:
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < limit + 1
               for v, limit in zip((x, y), SOURCE_SIZE)):
            raise ValueError(f"Invalid lane coordinate {(x, y)}")
        vertices.append((x, y))
        codes.append(code)
    if codes[-1] != "L":
        raise ValueError("Expected terminal L")
    # Coordinates can extend a fraction beyond the right/bottom edge.
    # Clip the raster, not the control points.
    xy = np.asarray(vertices, dtype=np.float64) * (np.asarray(SIZE) / SOURCE_SIZE)
    i = 0
    while i < len(points) - 1:
        if codes[i] == "L":
            yield xy[i], xy[i + 1]
            i += 1
        elif codes[i:i + 3] == ["C"] * 3 and i + 3 < len(points):
            a, b, c, d = xy[i:i + 4]
            # Linear interpolation error <= max |B''| / (8 * steps**2).
            curvature = 6 * max(np.linalg.norm(a - 2*b + c), np.linalg.norm(b - 2*c + d))
            steps = max(1, math.ceil(math.sqrt(curvature / (8 * CURVE_ERROR))))
            t = np.linspace(0, 1, steps + 1)[:, None]
            u = 1 - t
            path = u**3*a + 3*u**2*t*b + 3*u*t**2*c + t**3*d
            yield from zip(path[:-1], path[1:])
            i += 3
        else:
            raise ValueError(f"Malformed lane path codes: {codes}")


def _stroke(mask, start, end):
    """Rasterise a capsule, avoiding OpenCV's integer thickness rounding."""
    x, y = start
    dx, dy = end - start
    radius = WIDTH / 2
    left = max(0, math.floor(min(x, end[0]) - radius))
    top = max(0, math.floor(min(y, end[1]) - radius))
    right = min(SIZE[0], math.ceil(max(x, end[0]) + radius))
    bottom = min(SIZE[1], math.ceil(max(y, end[1]) + radius))
    # Resolve exact half-pixel ties consistently so axis-aligned lines occupy two rows/columns.
    px = np.arange(left, right) + (0.5 + 1e-9 - x)
    py = np.arange(top, bottom)[:, None] + (0.5 + 1e-9 - y)
    norm = dx*dx + dy*dy
    t = np.clip((px*dx + py*dy) / norm, 0, 1) if norm else 0
    inside = (px - t*dx)**2 + (py - t*dy)**2 <= radius**2
    mask[top:bottom, left:right][inside] = 255


def render_label(label, stem):
    """Return a uint8 binary mask and category counts. Do not infer connections."""
    if label["name"] != stem or len(label["frames"]) != 1:
        raise ValueError(f"Expected a single matching frame for {stem}")
    frame = label["frames"][0]
    if frame["timestamp"] != 10000 or not isinstance(frame["objects"], list):
        raise ValueError(f"Invalid BDD keyframe for {stem}")
    mask = np.zeros(SIZE[::-1], dtype=np.uint8)
    counts = {}
    ids = set()
    for obj in frame["objects"]:
        category = obj["category"]
        if not category.startswith("lane"):
            continue
        kind = category.removeprefix("lane/")
        attrs = obj["attributes"]
        if (kind not in CATEGORIES or attrs["direction"] not in ("parallel", "vertical")
                or attrs["style"] not in ("solid", "dashed") or obj["id"] in ids):
            raise ValueError(f"Invalid or duplicate lane object: {obj}")
        ids.add(obj["id"])
        counts[kind] = counts.get(kind, 0) + 1
        for start, end in segments(obj["poly2d"]):
            _stroke(mask, start, end)
    if counts and not mask.any():
        raise ValueError("All lane paths vanished")
    return mask, counts

