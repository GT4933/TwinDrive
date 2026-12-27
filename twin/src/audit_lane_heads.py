"""L4/L5. Frozen BDD lane loss and decoder diagnostics. Run from project."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from twin.src.v2_predictions import (MODELS, LANES, MANIFEST, OUTPUT, ROOT, NamedValidation,
                                     evaluation_loader, fp32_evaluation, load_model, manifest)
from src.utils.lane_probes import components, gradients
from src.utils.dataset import LF4_LANE_EXCLUSIONS
from src.utils.prepare_lane_masks import lane_index
from src.utils.lane_diagnostics import scores


def prevalence(counts):
    pixels = 360*640
    x = np.asarray(counts)
    return dict(images=len(x), positives=int(x.sum()), empty=int((x==0).sum()),
                fraction=float(x.mean()/pixels), percentiles=(np.percentile(x,[10,50,90])/pixels).tolist())


def inventory(rows):
    results = {}
    for split in ("train","val"):
        records = {r["name"]:r["sha256"] for r in rows if r["split"]==split}
        index = lane_index(ROOT/split,OUTPUT,records)
        if split=="train" and not LF4_LANE_EXCLUSIONS <= index.keys():
            raise ValueError("Missing exclusion")
        totals = defaultdict(list)
        for name,(path,h) in index.items():
            for label,p,expected in (("original",ROOT/split/"masks_lanes"/name,records[name][2]),
                                     ("overlay",path,h)):
                a = cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
                if a is None or a.shape!=(360,640) or sha256(a).hexdigest()!=expected:
                    raise ValueError(p)
                n = int((a>127).sum())
                totals[label].append(n)
                if split!="train" or name not in LF4_LANE_EXCLUSIONS:
                    totals[label+"_matched"].append(n)
        results[split] = {k:prevalence(v) for k,v in totals.items()}
    return results


def variants(head, features, z):
    yield "normal",z
    for i,name in enumerate(("mean_f2","mean_f4","mean_f8")):
        muted = list(features)
        x = muted[i]
        muted[i] = x.mean((2,3),keepdim=True).expand_as(x)
        yield name,head(*muted,z.shape[-2:])[:,0]
    # Remove within-cell detail while leaving the trained classifier intact.
    yield "half_proxy",F.interpolate(F.avg_pool2d(z[:,None],2),scale_factor=2,
                                     mode="bilinear",align_corners=False)[:,0]


def diagnostics(model,x,road,y,ego):
    if not ((y==0)|(y==1)).all():
        raise ValueError("Expected fully labelled BDD lanes")
    features = model.encoder(x)
    z,out = gradients(model,features,x.shape[-2:],(road,y,ego))
    fg = y==1
    out["positives"] = fg.sum((1,2))
    for name,logits in variants(model.lane_decoder,features,z):
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        pred = logits.sigmoid()>.5
        out[name+"_tp"] = (pred & fg).sum((1,2))
        out[name+"_fp"] = (pred & ~fg).sum((1,2))
        out[name+"_fn"] = (~pred & fg).sum((1,2))
        if name=="normal":
            for i in range(2):
                for j in range(2):
                    for key,mask in (("gt",fg),("pred",pred),("hit",pred & fg)):
                        out[f"{key}_{i}{j}"] = mask[:,i::2,j::2].sum((1,2))
            for part,start,end in (("upper",0,180),("lower",180,360)):
                out[part+"_gt"] = fg[:,start:end].sum((1,2))
                out[part+"_tp"] = (pred & fg)[:,start:end].sum((1,2))
            near = F.max_pool2d(pred.float()[:,None],5,1,2)[:,0]>0
            out["near"] = (near & fg).sum((1,2))
    matrix = torch.stack([v.double() for v in out.values()],1).cpu().numpy()
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid diagnostics")
    return [dict(zip(out,row.tolist())) for row in matrix]


def summary(rows):
    arrays = {k:np.array([v[k] for v in rows]) for k in rows[0]}
    means = {k:float(v.mean()) for k,v in arrays.items()}
    modes = {}
    for name in ("normal","mean_f2","mean_f4","mean_f8","half_proxy"):
        counts = {k:int(arrays[name+"_"+k].sum()) for k in ("tp","fp","fn")}
        modes[name] = dict(**counts,**scores(counts))
    return dict(means=means,modes=modes,empty=int((arrays["positives"]==0).sum()),
                median_norm={k:float(np.median(v)) for k,v in arrays.items() if k.startswith("norm_")})


def measure(key,loader,device):
    run,expected = MODELS[key]
    folder = Path(f"twin/weights_v2lf_run_{run}_seed42")
    config = json.loads((folder/"run.json").read_bytes())["args"]
    recipe = dict(lane_loss="tversky",tversky_alpha=.9,tversky_beta=.1,lane_overlap_weight=1.,
                  lane_focal_gamma=2.,task_weighting="fixed",pseudo_lanes=False,semantic_weight=0.)
    path = folder/"best_model.pth"
    if sha256(path.read_bytes()).hexdigest()!=expected or not recipe.items()<=config.items():
        raise ValueError("Unexpected checkpoint or recipe")
    meta = dict(sha256=expected)
    model,_ = load_model("v2lf",path,device,metadata=meta)
    model.eval().requires_grad_(False)
    if meta["training_manifest_sha256"]!=MANIFEST or meta["training_lane_manifest_sha256"]!=(
            LANES if key=="LF2" else MANIFEST):
        raise ValueError("Unexpected mask version")
    rows = {}
    with fp32_evaluation(device):
        for (images,road,lane,valid,ego),names in loader:
            if not valid.eq(1).all():
                raise ValueError("Invalid lane weight")
            data = diagnostics(model,*(v.to(device) for v in (images,road,lane,ego)))
            rows.update(zip(names,data,strict=True))
            if len(rows)%120==0:
                print(key,len(rows),flush=True)
    if len(rows)!=454 or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("Incomplete or modified checkpoint")
    return dict(meta=meta,recipe=recipe,summary=summary(list(rows.values())),frames=rows)


def main(dest):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dest.mkdir(parents=True,exist_ok=False)
    if sha256((OUTPUT/"manifest.json").read_bytes()).hexdigest()!=LANES:
        raise ValueError("LF2 manifest mismatch")
    rows = manifest()
    hashes = {r["name"]:r["sha256"] for r in rows if r["split"]=="val"}
    ds = NamedValidation(ROOT/"val",is_train=False,with_ego=True,bdd_lane_root=OUTPUT,validation_hashes=hashes)
    indices = [i for i,n in enumerate(ds.filenames) if n.startswith("bdd100k_")]
    if ds.filenames!=sorted(hashes) or len(indices)!=454:
        raise ValueError("Validation split mismatch")
    loader = evaluation_loader(torch.utils.data.Subset(ds,indices),device,8,0)
    for key in ("A","LF2"):
        result = measure(key,loader,device)
        (dest/(key+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    (dest/"inventory.json").write_text(json.dumps(inventory(rows),indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    main(parser.parse_args().dest)
