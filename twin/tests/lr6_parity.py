"""LR5 production image path vs batch-eight FP32 scoring. Evaluation only."""
from collections import Counter
import json

import cv2
import numpy as np
import torch

from twin.src.lr6_video import ROOT, WEIGHTS, EXPECTED, digest
from twin.src.v3_capture import decision, TrajectoryEngine
from twin.src.v2_predictions import ROOT as DATA, OUTPUT, manifest, evaluation_loader, fp32_evaluation
from twin.tests.inference_regression import ExperimentA, ObservedPipeline
from src.utils.dataset import TwinLiteNetDataset
from src.utils.checkpoints import load_model


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda")
    if digest(WEIGHTS)!=EXPECTED:
        raise ValueError("Unexpected LR5")
    hashes = {r["name"]:r["sha256"] for r in manifest() if r["split"]=="val"}
    dataset = TwinLiteNetDataset(DATA/"val",is_train=False,with_ego=True,bdd_lane_root=OUTPUT,
                                 validation_hashes=hashes)
    loader = evaluation_loader(dataset,device,8,0)
    net,_ = load_model("v2lf",WEIGHTS,device)
    pipe = ObservedPipeline(weights_path=WEIGHTS,use_ego=True,temporal=False)
    disabled = TrajectoryEngine(temporal=False)
    test = ExperimentA()
    rows = {}
    def record(module,args):
        pipe.last_input = args[0]
    with fp32_evaluation(device), pipe.model.register_forward_pre_hook(record):
        for batch in loader:
            inputs = batch[0].to(device)
            heads = [h[:,0].sigmoid().cpu().numpy() for h in net(inputs)]
            for i in range(len(inputs)):
                name = dataset.filenames[len(rows)]
                frame = cv2.imread(str(DATA/"val"/"images"/name))
                hud,data,fps = pipe.process_image(frame)
                test.check_frame(frame,hud,data,fps)
                p = pipe.last
                if not torch.equal(pipe.last_input[0],inputs[i]):
                    raise ValueError("Input mismatch "+name)
                for prob,mask,expected in zip((p.road_prob,p.lane_prob,p.ego_prob),
                        (p.road_mask,p.lane_mask,p.raw_ego_mask),heads,strict=True):
                    if not np.array_equal(prob,expected[i]) or not np.array_equal(mask,expected[i]>.5):
                        raise ValueError("Head mismatch "+name)
                if not np.array_equal(p.constrained_ego_mask,p.raw_ego_mask & p.road_mask):
                    raise ValueError("Ego mismatch")
                d = decision(data,p.geometry,p.road_mask,p.constrained_ego_mask)
                alt = disabled.process_frame(p.road_mask,p.lane_mask,None,p.lane_prob)
                decision(alt,p.geometry,p.road_mask,None)
                d["without_ego"] = alt["mode"]
                if d["offset"] is not None:
                    y,x = round(d["y"]),round(d["x"])
                    d["road_hit"] = int(batch[1][i,y,x])
                    d["ego_hit"] = int(batch[4][i,y,x])
                d["empty_ego"] = bool((batch[4][i]==0).all())
                rows[name] = d
            if len(rows)%160==0:
                print("Matched",len(rows),flush=True)
    if len(rows)!=658 or rows.keys()!=hashes.keys() or digest(WEIGHTS)!=EXPECTED:
        raise ValueError("Incomplete or modified inputs")
    print(Counter(d["mode"] for d in rows.values()))
    with (ROOT/"parity.json").open("x") as f:
        json.dump(dict(checkpoint=EXPECTED,frames=rows),f,allow_nan=False)


if __name__=="__main__":
    main()
