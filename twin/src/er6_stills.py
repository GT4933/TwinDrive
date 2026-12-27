"""Freeze all validation masks and positive lane probabilities for ER6."""
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from twin.src.v2_predictions import (MODELS, ROOT, OUTPUT, manifest, NamedValidation,
    evaluation_loader, fp32_evaluation, load_model, check_logits)
from twin.src.lr6_video import EXPECTED, WEIGHTS

CACHE = Path("outputs/er6/stills")
MODELS_ER = {"LR5": (WEIGHTS, EXPECTED), **{
    k: (Path(f"twin/weights_v2lf_run_{run}_seed42/best_model.pth"), h)
    for k,(run,h) in MODELS.items() if k in ("A","LF2")}}


def capture():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hashes = {r["name"]:r["sha256"] for r in manifest() if r["split"]=="val"}
    ds = NamedValidation(ROOT/"val",is_train=False,with_ego=True,bdd_lane_root=OUTPUT,
                         validation_hashes=hashes)
    loader = evaluation_loader(ds,device,8,0)
    CACHE.mkdir(parents=True,exist_ok=True)
    for key,(path,h) in MODELS_ER.items():
        if sha256(path.read_bytes()).hexdigest()!=h:
            raise ValueError(key)
        dest = CACHE/(key+".npz")
        if dest.exists():
            continue
        model,_ = load_model("v2lf",path,device)
        masks,values,names = [],[],[]
        with fp32_evaluation(device):
            for (images,*_),batch in loader:
                logits = model(images.to(device))
                check_logits(logits,"ER6")
                r,l,e = [a[:,0].sigmoid().cpu().numpy() for a in logits]
                masks.append(np.packbits(np.stack([r>.5,l>.5,(e>.5)&(r>.5)],1),axis=-1))
                values.append(l[l>.5])
                names.extend(batch)
        if names!=sorted(hashes) or len(names)!=658:
            raise ValueError("Validation population changed")
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, names=names, masks=np.concatenate(masks), values=np.concatenate(values), checkpoint=h)
        temp.replace(dest)
        print(key,len(names),flush=True)


if __name__=="__main__":
    capture()
