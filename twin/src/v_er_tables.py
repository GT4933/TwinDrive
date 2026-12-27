"""Export compact condition and clip tables from the verified V1–V3 reports."""
import argparse
import csv
import json
from pathlib import Path


def fmt(v):
    return f"{100*float(v):.2f}" if v else "—"


def tables(folder):
    with (folder/"conditions.csv").open(newline="",encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    video = json.loads((folder/"video_summary.json").read_bytes())
    text = ["# A and LR5 validation tables", "",
            "See the [findings and limitations](g3_v1_v3_er.md). Each pair is A / LR5. IoUs are foreground percentages. A dash means undefined. An asterisk marks fewer than 30 images or 10 groups. Rows across axes overlap. Counts of targets and hits include abstentions only in the frame denominator.", ""]
    for domain in ("bdd","idd","semantic"):
        text.extend(["## "+domain.upper(),""])
        cols = ["Condition","Value","Frames","Groups","Road IoU"]
        if domain=="bdd":
            cols += ["Lane IoU","Ego IoU","TR ego hits / targets per model","ER ego hits / targets per model"]
        elif domain=="idd":
            cols += ["TR targets","ER targets"]
        text.extend([" | ".join(cols)," | ".join(["---"]*len(cols))])
        selected = [r for r in rows if r["domain"]==domain]
        er = {(r["condition"],r["value"]):r for r in selected if r["policy"]=="er"}
        for r in selected:
            if r["policy"]=="er":
                continue
            def pair(metric):
                return " / ".join(fmt(r[m+"_"+metric]) for m in ("A","LR5"))
            fields = [r["condition"],r["value"],r["images"]+("*" if r["small"]=="True" else ""),
                      r["groups"],pair("road_iou")]
            if domain=="bdd":
                fields += [pair("lane_iou"),pair("ego_iou")]
            if domain!="semantic":
                for data in (r,er[r["condition"],r["value"]]):
                    fields.append(" · ".join((data[m+"_ego_hits"]+"/" if domain=="bdd" else "")
                                             +data[m+"_targets"] for m in ("A","LR5")))
            text.append(" | ".join(fields))
        text.append("")
    text.extend(["## Video", "", "Each cell gives active targets / mode changes / opposite-direction recoveries across gaps. The final column counts simultaneous opposite directions between models under ER. All clips are shown. The pool excludes challenge.mp4.", "",
                 "Group or clip | Frames | A TR | A ER | LR5 TR | LR5 ER | ER opposite",
                 "--- | --- | --- | --- | --- | --- | ---"])
    for group,v in sorted(video.items(),key=lambda item:(".mp4" in item[0],item[0])):
        cells = [group,str(v["A_tr"]["frames"])]
        for tag in ("A_tr","A_er","LR5_tr","LR5_er"):
            cells.append(" / ".join(str(v[tag][k]) for k in ("targets","changes","gap_reversals")))
        text.append(" | ".join(cells+[str(v["A_er_vs_LR5_er"]["opposite"])]))
    return "\n".join(text)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    with args.out.open("x",encoding="utf8") as f:
        f.write(tables(args.folder))
