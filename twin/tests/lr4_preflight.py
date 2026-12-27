"""Read-only LR4 recipe, loader, AMP and frozen FP32 checks. Never invokes train()."""
import csv
import json
from pathlib import Path
import shutil
import tempfile

import torch
from torch.utils.data import default_collate

from twin.src import train as t
from twin.src.v2_predictions import LANES, MANIFEST, MODELS, OUTPUT, manifest
from src.utils.checkpoints import load_model
from src.utils.lane_probes import loss_recipe

DEST = "twin/weights_v2lf_run_lr5_tv70_seed42"
OPTIONS = f"""--arch v2lf --lane-version g3_lane_v1 --seed 42
--batch-size 8 --workers 0 --lr 0.0005
--semantic-weight 0 --no-pseudo-lanes --geometric-aug
--lane-loss tversky --tversky-alpha 0.7 --tversky-beta 0.3
--lane-overlap-weight 1.0 --lane-focal-gamma 2 --task-weighting fixed
--max-updates 5480 --val-every-updates 548
--out-dir {DEST}"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def folder(key):
    return Path(f"twin/weights_v2lf_run_{MODELS[key][0]}_seed42")


def read_json(path):
    return json.loads(path.read_bytes())


def verify_run(key, loader, device):
    root = folder(key)
    run = read_json(root/"run.json")
    path = root/"best_model.pth"
    expected = MODELS[key][1]
    require(t.digest(path.read_bytes())==expected,"Checkpoint digest")
    with (root/"train_log.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["score"]]
    require([int(r["updates"]) for r in rows]==list(range(548,5481,548)), "Validation schedule")
    best = max(rows,key=lambda r:float(r["score"]))
    for name in ("best_model.pth","latest_model.pth"):
        state = torch.load(root/name,map_location="cpu",weights_only=True)
        require(state["run_id"]==run["run_id"] and state["identity"]==run["identity"],"Run identity")
        require(state["progress"]["best_update"]==int(best["updates"]),"Best update mismatch")
        if name=="latest_model.pth":
            require(state["done"] and state["progress"]["updates"]==5480,"Incomplete run")
        else:
            require(state["progress"]["updates"]==int(best["updates"]) and
                    float(best["score"])==state["best_score"],"Best score mismatch")
    ref = read_json(Path("outputs/lf6_lane_evaluation")/
                    ("experiment_A.json" if key=="A" else "lf2_seed42.json"))
    require(ref["checkpoint"]["sha256"]==expected,"Wrong reference")
    lane = ref["lanes"]["g3_lane_v1"]
    metrics = dict(ref["shared"], **{"bdd_ll_"+k:lane[k] for k in ("iou","precision","recall")})
    model,_ = load_model("v2lf",path,device)
    model.requires_grad_(False)
    _,actual = t.evaluate_batches(model,loader,device)
    require(len(metrics)==15 and all(actual[k]==v for k,v in metrics.items()), "FP32 metric mismatch")
    require(t.selection_score(actual)==lane["score"] and t.digest(path.read_bytes())==expected,
            "Reference score or checkpoint changed")
    print(key, "FP32 verified", lane["score"], flush=True)


@torch.no_grad()
def preflight():
    torch.set_num_threads(1)
    args = t.parse_args(OPTIONS.split())
    run = read_json(folder("LF2")/"run.json")
    require(run["args"]["tversky_alpha"]==.9 and run["args"]["tversky_beta"]==.1,"Control recipe")
    require(vars(args)==dict(run["args"],tversky_alpha=.7,tversky_beta=.3,out_dir=DEST),"Recipe drift")
    require(not Path(DEST).exists(),"Proposed output already exists")
    with tempfile.TemporaryFile(dir=Path(DEST).parent) as f:
        f.write(b"lr4")
    print("Free GiB",shutil.disk_usage("twin").free/2**30,flush=True)
    device = torch.device("cuda")
    t.seed_run(args.seed)
    print(torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
    rows = manifest()
    require(t.digest((OUTPUT/"manifest.json").read_bytes())==LANES,"Overlay digest")
    train,val = t.make_loaders(args,device,True)
    ds = train.dataset
    ids = ds.filenames
    with Path("docs/g3_lane_lf4_review.csv").open(newline="") as f:
        excluded = {r["name"] for r in csv.DictReader(f) if r["lane_recommendation"]=="exclude"}
    require(len(excluded)==6 and excluded==ds.bdd_lane_exclusions,"LF4 policy drift")
    identity = t.provenance(dict(manifest_sha256=MANIFEST,pseudo_sha256=None),device)
    identity.update(lane_manifest=LANES,lane_exclusions=sorted(excluded))
    require(identity==run["identity"],f"Environment drift {identity}")
    for split,dataset,n in (("train",ds,4379),("val",val.dataset,658)):
        expected = sorted(r["name"] for r in rows if r["split"]==split and r["domain"] in ("bdd","idd"))
        require(len(expected)==n and dataset.filenames==expected,"Loader mismatch "+split)
    require(len(train)==548 and len(val)==83 and len(ds.bdd_lanes)==2976 and
            len(val.dataset.bdd_lanes)==454 and not val.dataset.bdd_lane_exclusions,"Coverage")
    for epoch in range(1,11):
        train.sampler.reset(epoch)
        expected = torch.randperm(4379,generator=torch.Generator().manual_seed(42+epoch)).tolist()
        require(train.sampler.order==expected,"Ordering drift")
    train.sampler.reset(1)
    order = train.sampler.order
    skip = [ids.index(name) for name in sorted(excluded)]
    idd = [i for i,n in enumerate(ids) if n.startswith("idd_lite_")]
    bdd = [i for i,n in enumerate(ids) if n in ds.bdd_lanes and n not in excluded]
    require(len(idd)==1403 and len(bdd)==2970,"Supervision population")
    model = t.ARCHS[args.arch]().to(device).eval().requires_grad_(False)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    criterion = t.TwinLiteLoss(**loss_recipe(vars(args)))
    weighting = t.TaskWeighting(["drivable","lane","ego"],mode=args.task_weighting)
    for label,indices in (("first",order[:8]),("last",order[-3:]),("IDD",idd[:8]),
                          ("excluded",skip),("mixed",skip+bdd[:2])):
        batch,weights = default_collate([ds[(1,i)] for i in indices])
        targets = t.unpack(batch,device)
        with torch.amp.autocast("cuda"):
            logits,losses = t.compute_losses(model,criterion,*targets,road_weights=weights.to(device))
            total = weighting(losses)
        counts = [int(losses.weight_sums[k]) for k in ("drivable","lane","ego")]
        expected = [len(indices),sum(ids[i] in ds.bdd_lanes and ids[i] not in excluded for i in indices),
                    sum(ids[i] in ds.bdd_lanes for i in indices)]
        require(counts==expected and all(torch.isfinite(v).all() for v in (*logits,total)),label)
        require(counts[1] or float(losses["lane"])==0,"Absent lane loss")
        print(label,counts,float(total),flush=True)
    require(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),"State changed")
    for key in ("A","LF2"):
        verify_run(key,val,device)
    require(not Path(DEST).exists(),"Unexpected destination")
    print("LR4 software checks passed")


if __name__=="__main__":
    preflight()
