"""V4.3. Compare a separate public lane candidate to all g3 splits and raw IDD-Lite."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from .v4_idd import SIZE, digest, manifest, read, thumb


def normalized(images):
    x = np.asarray(images, dtype=np.float32).reshape(len(images),-1)
    x = x - x.mean(axis=1,keepdims=True)
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)


def nearest(query, reference, names):
    # Screen whole-frame brightness/contrast changes after common spatial resampling.
    score = normalized(query) @ normalized(reference).T
    best = score.argmax(axis=1)
    return [dict(name=names[j],correlation=float(score[i,j])) for i,j in enumerate(best)]


def polygons(raw):
    result = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        label,*values = line.split()
        xy = np.asarray(values,dtype=float).reshape(-1,2)
        if label!="11" or len(xy)<3 or not np.all((xy>=0)&(xy<=1)):
            raise ValueError("Invalid class-11 polygon")
        result.append(xy)
    return result


def inspect(path):
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(path)
    label = path.with_suffix(".txt").read_bytes()
    shapes = polygons(label)
    resized = cv2.resize(image,SIZE)
    mask = np.zeros(SIZE[::-1],np.uint8)
    for xy in shapes:
        cv2.fillPoly(mask,[np.rint(xy*SIZE).astype(np.int32)],1)
    return dict(name=path.name,video=path.stem.split("_frame_")[0],size=list(image.shape[:2][::-1]),
                polygons=len(shapes),pixels_labeled=int(mask.sum()),label_hash=digest(label),
                file_hash=digest(data),pixels=digest(image),processed=digest(resized)),thumb(resized)


def compare(base,local):
    rows = manifest()
    idd = json.loads((local/"idd.json").read_bytes())["frames"]
    with np.load(local/"thumbnails.npz",allow_pickle=False) as z:
        g3, raw = z["g3"],z["idd"]
    paths = sorted((base/"external").glob("*.jpg"))
    stems = {p.stem for p in paths}
    if len(stems)!=316 or stems!={p.stem for p in (base/"external").glob("*.txt")}:
        raise ValueError("External image/label inventory mismatch")
    for key,ext in (("images",".jpg"),("labels",".txt")):
        index = json.loads((base/(key+".json")).read_bytes())
        if {p["name"] for p in index}!={name+ext for name in stems}:
            raise ValueError("Candidate files differ from public index")
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(inspect,paths))
    items = [r for r,_ in pairs]
    q = np.stack([t for _,t in pairs])
    summary = dict(external_images=len(items),videos=dict(Counter(r["video"] for r in items)),
                   sizes=dict(Counter(str(r["size"]) for r in items)),
                   polygons=sum(r["polygons"] for r in items),
                   empty_masks=sum(r["pixels_labeled"]==0 for r in items),
                   unique_external_pixels=len({r["pixels"] for r in items}),
                   idd_exact={k:len({r[k] for r in items}&{r[k] for r in idd})
                              for k in ("file_hash","pixels","processed")},
                   idd_stem_matches=len(stems & {r["frame"] for r in idd}))
    near = {}
    for split in ("train","val","val_semantic"):
        ix = [i for i,r in enumerate(rows) if r["split"]==split]
        names = [rows[i]["name"] for i in ix]
        matches = nearest(q,g3[ix],names)
        for item,match in zip(items,matches,strict=True):
            item[split]=match
        near[split] = dict(references=len(ix),maximum=max(r["correlation"] for r in matches),
                           exact=len({r["processed"] for r in items}&{rows[i]["sha256"][0] for i in ix}))
    train = [i for i,r in enumerate(idd) if r["split"]=="train"]
    val = [i for i,r in enumerate(idd) if r["split"]=="val"]
    test = [i for i,r in enumerate(idd) if r["split"]=="test"]
    for split,ix in (("raw_idd",range(len(idd))),("idd_test",test)):
        matches = nearest(q,raw[list(ix)],[idd[i]["name"] for i in ix])
        near[split] = dict(references=len(ix),maximum=max(r["correlation"] for r in matches))
        for item,match in zip(items,matches,strict=True):
            item[split]=match
    local_matches = nearest(raw[val],raw[train],[idd[i]["name"] for i in train])
    for i,match in zip(val,local_matches,strict=True):
        match["query"]=idd[i]["name"]
    summary.update(screen=near,idd_val_train_max=max(r["correlation"] for r in local_matches))
    print(json.dumps(summary,indent=2))
    return dict(summary=summary,external=items,idd_val_train=local_matches)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    result=compare(args.base,args.base/"local")
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)

