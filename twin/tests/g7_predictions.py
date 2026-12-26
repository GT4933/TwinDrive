"""Create sparse inputs for the G7 audit in a fresh directory."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from twin.tests.inference_regression import REFERENCE, MANIFEST_SHA, VAL, CHECKPOINT_SHA, digest
from src.utils.checkpoints import load_model
from src.utils.dataset import TwinLiteNetDataset
from src.utils.evaluation import evaluation_loader, fp32_evaluation, check_logits
from src.utils.prepare_lane_masks import OUTPUT
from src.utils.split_data import Sample


def cache(root):
    assert digest(VAL.parent / "manifest.json") == MANIFEST_SHA
    assert digest(OUTPUT / "manifest.json") == "91cc578b076aea3691f3c7775437ae4449cba45f260cc26897cbb831d86b8a27"
    lf = REFERENCE.parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth"
    assert digest(REFERENCE) == CHECKPOINT_SHA
    assert digest(lf) == "b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7"
    entries = json.loads((VAL.parent / "manifest.json").read_bytes())
    val = {v["name"]:v for v in entries if v["split"]=="val"}
    ds = TwinLiteNetDataset(VAL, is_train=False, with_ego=True, bdd_lane_root=OUTPUT,
                            validation_hashes={k:v["sha256"] for k,v in val.items()})
    assert ds.filenames == sorted(val) and len(ds)==658
    names = [(k, Sample("val", k, *map(Path,val[k]["sources"])).group_key) for k in ds.filenames]
    root.mkdir(exist_ok=False)
    (root / "cache").mkdir()
    (root / "names.json").write_text(json.dumps(names))
    device = torch.device("cuda")
    for key, path in [("A",REFERENCE), ("LF2",lf)]:
        model,_ = load_model("v2lf",path,device)
        index = 0
        with fp32_evaluation(device):
            for images, road, _, valid, ego in evaluation_loader(ds,device,8,0):
                logits = model(images.to(device))
                check_logits(logits,"G7")
                probs = [head[:,0].sigmoid().cpu().numpy() for head in logits]
                for j in range(len(images)):
                    rp, lp, ep = [arr[j] for arr in probs]
                    assert bool(valid[j]) == (names[index][1][0]=="bdd")
                    gt = ego[j].numpy() if valid[j] else np.zeros_like(rp)
                    rg = road[j].numpy()
                    masks = np.stack([rp>.5,rp>.64,ep>.5,gt>0,rg==1,rg==255,ep>.75,ep>.90])
                    idx = np.flatnonzero(lp.ravel()>(.5 if key=="A" else .35)).astype("int32")
                    np.savez(root / "cache" / f"{key}_{index}.npz",
                             masks=np.packbits(masks,axis=-1),idx=idx,p=lp.ravel()[idx])
                    index += 1
        assert index == len(ds)


if __name__=="__main__":
    cache(Path(sys.argv[1]))
