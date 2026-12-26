"""V2 condition inventory. Subsets depend on images and annotations only."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from .prepare_lane_masks import OUTPUT, LABELS
from .split_data import ROOT, SIZE, Sample, read
from .v1_audit import manifest


def bdd_labels(label, stem):
    if label["name"] != stem or len(label["frames"]) != 1 or label["frames"][0]["timestamp"] != 10000:
        raise ValueError(f"Wrong BDD keyframe for {stem}")
    attrs = label["attributes"]
    if set(attrs) != {"timeofday", "scene", "weather"} or not all(attrs.values()):
        raise ValueError(f"Unexpected condition fields for {stem}")
    fields = dict(attrs)
    for a,b in (("timeofday","weather"), ("timeofday","scene"), ("weather","scene")):
        fields[a+"+"+b] = attrs[a]+" / "+attrs[b]
    fields["timeofday+weather+scene"] = " / ".join(attrs[k] for k in ("timeofday","weather","scene"))
    objects = label["frames"][0]["objects"]
    boxes = [o for o in objects if "box2d" in o]
    fields["box_count"] = "0" if not boxes else "1-9" if len(boxes)<10 else "10-24" if len(boxes)<25 else "25+"
    for prop in ("occluded", "truncated"):
        values = [o["attributes"][prop] for o in boxes]
        fields[prop] = "no boxes" if not boxes else "any" if any(values) else "none"
    tags = set()
    for obj in objects:
        tags.add("category:"+obj["category"])
        for key, val in obj.get("attributes", {}).items():
            if key in ("direction", "style", "trafficLightColor") and val != "none":
                tags.add(key+":"+val)
    return fields, sorted(tags)


def inspect(row, lanes):
    name = row["name"]
    sample = Sample(row["split"], name, *map(Path, row["sources"]))
    image = read(ROOT / sample.split / "images" / name)
    mask = read(ROOT / sample.split / "masks_drivable" / name)
    if [sha256(x).hexdigest() for x in (image,mask)] != row["sha256"][:2]:
        raise ValueError(f"Altered evaluation input {name}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pixel = dict(brightness=float(gray.mean()), contrast=float(gray.std()),
                 highlights=float((gray >= 250).mean()), shadows=float((gray <= 15).mean()),
                 edge_energy=float(cv2.Laplacian(gray, cv2.CV_32F).var()))
    fields, tags = {}, []
    extra = {}
    if sample.domain == "bdd":
        lane = lanes[name]
        path = LABELS / "val" / (sample.image.stem+".json")
        raw = path.read_bytes()
        if lane["source"] != path.as_posix() or sha256(raw).hexdigest() != lane["json_sha256"]:
            raise ValueError(f"Changed source label {path}")
        fields, tags = bdd_labels(json.loads(raw), sample.image.stem)
        fields["lane_pixels"] = "empty" if not lane["pixels"] else "1-999" if lane["pixels"]<1000 else "1000+"
        extra.update(source=path.as_posix(), sha256=lane["json_sha256"])
    else:
        # Keep each taxonomy separate, including raw 255 for void presence.
        ids = read(sample.road)
        resized = cv2.resize(ids, SIZE, interpolation=cv2.INTER_NEAREST)
        if not np.array_equal(mask, np.where(resized==255,128,np.where(resized==0,255,0))):
            raise ValueError(f"Wrong class map {name}")
        tags = ["raw_id:"+str(i) for i in np.unique(ids)]
    return dict(domain=sample.domain, group=sample.group_key[1], fields=fields, tags=tags,
                pixels=pixel, valid=int((mask!=128).sum()), positive=int((mask==255).sum()), **extra)


def inventory(lane_sha):
    raw = (OUTPUT/"manifest.json").read_bytes()
    if sha256(raw).hexdigest() != lane_sha:
        raise ValueError("LF2 manifest changed")
    lanes = {r["name"]:r for r in json.loads(raw)["masks"] if r["split"]=="val"}
    rows = [r for r in manifest() if r["split"] in ("val","val_semantic")]
    paths = Counter(p.stem for p in LABELS.glob("*/*.json"))
    if sum(paths.values()) != 100000:
        raise ValueError("Incomplete BDD metadata catalog")
    for r in rows:
        if r["domain"] != "idd" and paths[Path(r["sources"][0]).stem] != int(r["domain"]=="bdd"):
            raise ValueError(f"Metadata coverage changed for {r['name']}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = pool.map(lambda row: inspect(row, lanes), rows)
        data = {r["name"]:v for r,v in zip(rows, values, strict=True)}
    if Counter(r["domain"] for r in data.values()) != {"bdd":454,"idd":204,"semantic":941}:
        raise ValueError("Unexpected condition population")
    bounds = {}
    for domain in ("bdd","idd","semantic"):
        items = [r for r in data.values() if r["domain"]==domain]
        bounds[domain] = {}
        for key in items[0]["pixels"]:
            lo,hi = np.percentile([r["pixels"][key] for r in items],[25,75])
            bounds[domain][key] = [float(lo),float(hi)]
            for r in items:
                x = r["pixels"][key]
                r["fields"][key] = "low" if x < lo else "high" if x > hi else "middle"
        tags = sorted(set().union(*(r["tags"] for r in items)))
        for r in items:
            for key in tags:
                r["fields"][key] = "present" if key in r["tags"] else "absent"
            r["fields"]["all"] = "all"
    return dict(metadata_files=sum(paths.values()), quartiles=bounds, frames=data)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError(path)
    cv2.setNumThreads(1)
    data = inventory("91cc578b076aea3691f3c7775437ae4449cba45f260cc26897cbb831d86b8a27")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    print("Verified", len(data["frames"]), "frames")

