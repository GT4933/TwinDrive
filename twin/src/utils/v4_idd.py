"""V4.1/4.3. Read-only IDD correspondence audit, with separate derived reports."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from .split_data import ROOT, SIZE, FOLDERS, read
from .v1_audit import MANIFEST, manifest

RAW = Path("data/raw/idd20k_lite")


def digest(a):
    return sha256(a).hexdigest()


def thumb(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48,27), interpolation=cv2.INTER_AREA)


def check(path, records):
    split, seq, file = path.relative_to(RAW/"leftImg8bit").parts
    frame = file.removesuffix("_image.jpg")
    name = f"idd_lite_{seq}_{frame}.png"
    image = read(path, cv2.IMREAD_COLOR)
    resized = cv2.resize(image, SIZE)
    result = dict(name=name,split=split,sequence=seq,frame=frame,path=path.as_posix(),
                  size=list(image.shape[:2][::-1]),file_hash=digest(path.read_bytes()),
                  pixels=digest(image),processed=digest(resized))
    if split!="test":
        folder = RAW/"gtFine"/split/seq
        road_path = folder/f"{frame}_label.png"
        ids = read(road_path)
        inst = read(folder/f"{frame}_inst_label.png")
        if ids.shape!=image.shape[:2] or ids.shape!=inst.shape or ids.dtype!=np.uint8:
            raise ValueError(f"Unaligned IDD maps {name}")
        if np.any((ids>6)&(ids!=255)):
            raise ValueError(f"Unknown semantic ID {name}")
        source = records[name]
        if source["split"]!=split or source["sources"]!=[path.as_posix(),road_path.as_posix()]:
            raise ValueError(f"Source mismatch {name}")
        target = cv2.resize(ids,SIZE,interpolation=cv2.INTER_NEAREST)
        expected = [resized,np.where(target==255,128,np.where(target==0,255,0)).astype(np.uint8),
                    np.zeros_like(target),np.zeros_like(target)]
        for folder,arr,h in zip(FOLDERS,expected,source["sha256"],strict=True):
            actual = read(ROOT/split/folder/name)
            if digest(arr)!=h or not np.array_equal(actual,arr):
                raise ValueError(f"Processed mismatch {name} {folder}")
        result.update(semantic=road_path.as_posix(),ids=np.unique(ids).tolist(),
                      inst_ids=np.unique(inst).tolist(),same=np.array_equal(ids,inst),
                      void=int((target==255).sum()))
    return result,thumb(resized)


def overlaps(a,b):
    return {key:len({r[key] for r in a}&{r[key] for r in b})
            for key in ("name","sequence","frame","file_hash","pixels","processed")}


def export_keys(items, path):
    train = {r["frame"] for r in items if r["split"]=="train"}
    keys = ("sequence","frame","name","path","semantic","file_hash","pixels","processed")
    with path.open("x",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*keys,"frame_stem_also_in_train"])
        for r in items:
            if r["split"]=="val":
                writer.writerow([*(r[k] for k in keys), int(r["frame"] in train)])


def audit(dest):
    rows = manifest()
    records = {r["name"]:r for r in rows if r["domain"]=="idd"}
    paths = sorted((RAW/"leftImg8bit").glob("*/*/*_image.jpg"))
    expected = set(paths)
    for path in paths:
        split,seq,file = path.relative_to(RAW/"leftImg8bit").parts
        if split!="test":
            for suffix in ("_label.png","_inst_label.png"):
                expected.add(RAW/"gtFine"/split/seq/(file.removesuffix("_image.jpg")+suffix))
    extra = [p.as_posix() for p in RAW.rglob("*") if p.is_file() and p not in expected]
    with ThreadPoolExecutor(max_workers=5) as pool:
        pairs = list(pool.map(lambda p:check(p,records),paths))
    items = [r for r,_ in pairs]
    if Counter(r["split"] for r in items)!={"train":1403,"val":204,"test":404} or (
            {r["name"] for r in items if r["split"]!="test"}!=records.keys()):
        raise ValueError("Unexpected IDD population")
    splits = {s:[r for r in items if r["split"]==s] for s in ("train","val","test")}
    report = dict(manifest=MANIFEST,extra_files=extra,
                  other_idd_files=[p.as_posix() for p in Path("data/raw/idd_lite").rglob("*") if p.is_file()],
                  overlaps={a+"_"+b:overlaps(splits[a],splits[b]) for a,b in combinations(splits,2)})
    for split,part in splits.items():
        report[split] = dict(images=len(part),sequences=len({r["sequence"] for r in part}),
            sizes=dict(Counter(str(r["size"]) for r in part)),unique_pixels=len({r["pixels"] for r in part}),
            semantic_maps=sum("ids" in r for r in part),identical_inst=sum(r.get("same",False) for r in part),
            semantic_ids=sorted({v for r in part for v in r.get("ids",[])}),
            inst_ids=sorted({v for r in part for v in r.get("inst_ids",[])}),
            void_pixels=sum(r.get("void",0) for r in part))
    print(json.dumps(report),flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    (dest/"idd.json").write_text(json.dumps(dict(report=report,frames=items),indent=2))
    export_keys(items,dest/"validation_keys.csv")
    by_name = {r["name"]:t for r,t in pairs if r["split"]!="test"}

    def reference(r):
        if r["domain"]=="idd":
            return by_name[r["name"]]
        image = read(ROOT/r["split"]/"images"/r["name"])
        if digest(image)!=r["sha256"][0]:
            raise ValueError(f"Altered g3 image {r['name']}")
        return thumb(image)

    with ThreadPoolExecutor(max_workers=5) as pool:
        thumbs = np.stack(list(pool.map(reference,rows)))
    np.savez(dest/"thumbnails.npz",g3=thumbs,idd=np.stack([t for _,t in pairs]))
    print("Verified",len(thumbs),"g3 images")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    cv2.setNumThreads(1)
    audit(parser.parse_args().output)

