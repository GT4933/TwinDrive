"""Check LR4 design, LR5 checkpoints, history, validation and frozen acceptance rules."""
import csv
import json
import math
import torch

from twin.tests.lr4_preflight import OPTIONS, folder, read_json, require, t
from twin.src.lr6_video import RUN, ROOT, EXPECTED, WEIGHTS, digest


def read_log(path):
    with (path/"train_log.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def scores(report):
    lanes = report["lanes"]["g3_lane_v1"]
    return dict(report["shared"],score=lanes["score"],
                **{"bdd_ll_"+k:lanes[k] for k in ("iou","precision","recall")})


def gates(a,control,new):
    floors = dict(bdd_da_miou=.005,idd_da_miou=.01,bdd_ego_miou=.01,
                  bdd_da_precision=.01,bdd_ll_precision=.01,bdd_ll_recall=.01)
    out = {k:new[k]>=a[k]-v for k,v in floors.items()}
    out.update(score=new["score"]>a["score"],bdd_ll_iou=new["bdd_ll_iou"]>a["bdd_ll_iou"],
               intervention=new["bdd_ll_recall"]>control["bdd_ll_recall"])
    return out


def check():
    torch.set_num_threads(1)
    run = read_json(RUN/"run.json")
    lf = read_json(folder("LF2")/"run.json")
    require(run["args"]==vars(t.parse_args(OPTIONS.split()))==dict(lf["args"],
            tversky_alpha=.7,tversky_beta=.3,out_dir=str(RUN).replace(chr(92),"/")),"Recipe drift")
    require(run["identity"]==lf["identity"] and run["run_id"] not in
            (lf["run_id"],read_json(folder("A")/"run.json")["run_id"]),"Identity")
    require(digest(WEIGHTS)==EXPECTED,"Best hash")
    rows = read_log(RUN)
    full = [x for x in rows if x["epoch_complete"]=="True"]
    require(len(full)==10 and all([int(x["train_"+task+"_images"]) for task in
            ("drivable","lane","ego")]==[4379,2970,2976] for x in full),"Train counts")
    refs = [read_json(ROOT.parent/"lf6_lane_evaluation"/p) for p in ("experiment_A.json","lf2_seed42.json")]
    new = read_json(ROOT/"LR5.json")
    for ref,key in zip(refs,("A","LF2")):
        require(ref["checkpoint"]["sha256"]==digest(folder(key)/"best_model.pth"),key)
    for ref in refs+[new]:
        require(ref["batch_size"]==8 and ref["precision"]=="FP32" and ref["images"]==658
                and ref["decision"]=="sigmoid > 0.5" and ref["g3_manifest_sha256"]==run["identity"]["manifest"]
                and ref["lanes"]["g3_lane_v1"]["manifest_sha256"]==run["identity"]["lane_manifest"],"Evaluation setup")
    a,c,n = map(scores,refs+[new])
    valid = [x for x in rows if x["score"]]
    require([int(x["updates"]) for x in valid]==list(range(548,5481,548)),"Schedule")
    for x in valid:
        require(x["eval_precision"]=="fp32" and x["lane_version"]=="g3_lane_v1" and
                [int(x["val_"+k+"_images"]) for k in ("drivable","lane","ego")]==[658,454,454]
                and all(math.isfinite(float(x[k])) for k in (*n,"val_loss","train_loss"))
                and float(x["score"])==(float(x["bdd_da_miou"])+float(x["bdd_ll_iou"]))/2,"Validation")
    best = max(valid,key=lambda x:float(x["score"]))
    require(len(n)==16 and new["checkpoint"]["sha256"]==EXPECTED and
            int(best["updates"])==new["checkpoint"]["update"] and
            all(float(best[k])==v for k,v in n.items()),"FP32 parity")
    for name,x in (("best_model.pth",best),("latest_model.pth",rows[-1])):
        state = torch.load(RUN/name,map_location="cpu",weights_only=True)
        step = int(x["updates"])
        require(all(state[k]==run[k] for k in ("identity","args","run_id")),"Saved run")
        require(state["progress"]["updates"]==step and state["done"]==(step==5480) and
                state["progress"]["best_update"]==int(best["updates"]) and
                state["best_score"]==float(best["score"]) and
                state["scheduler_state_dict"]["last_epoch"]==step,"State mismatch")
        require({int(v["step"]) for v in state["optimizer_state_dict"]["state"].values()}=={step},"AdamW")
        require(all(torch.isfinite(v).all() for v in state["model_state_dict"].values()),"Model")
        require(all(float(x[k])==v for k,v in state["metrics"].items()) and
                state["val_loss"]==float(x["val_loss"]),"Saved validation")
        require(len(state["history"])==rows.index(x)+1 and all(
            all(str(r.get(k,""))==v for k,v in record.items())
            for r,record in zip(state["history"],rows)),"Log mismatch")
    control = {x["updates"]:x for x in read_log(folder("LF2")) if x["score"]}
    matched = {}
    for x in valid:
        u = x["updates"]
        matched[u] = {k:100*(float(x[k])-float(control[u][k])) for k in n}
    result = dict(A=a,LF2=c,LR5=n,gates=gates(a,c,n),matched_delta_pp=matched,
                  all_rows={x["updates"]:gates(a,c,{k:float(x[k]) for k in n}) for x in valid})
    print(result["gates"])
    with (ROOT/"selection.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    check()
