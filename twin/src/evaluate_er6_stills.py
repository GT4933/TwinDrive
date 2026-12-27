"""Replay frozen validation masks, compare TR decisions and check the ER HUD."""
from collections import Counter
import json

import cv2
import numpy as np
from twin.src.er6_stills import CACHE, ROOT, MODELS_ER
from twin.src.lr6_compare import load, ROOT as LR6
from twin.src.v3_capture import decision, TrajectoryEngine
from src.infer import HUDVisualizer, guidance_status
from src.utils.frame_geometry import FrameGeometry


def evaluate(dest):
    cv2.setNumThreads(1)
    dest.mkdir(parents=True,exist_ok=True)
    old = load(LR6.parent/"v2/primary.json")["results"]
    old["LR5"] = load(LR6/"parity.json")
    hud = HUDVisualizer()
    for key,(_,digest) in MODELS_ER.items():
        with np.load(CACHE/(key+".npz"),allow_pickle=False) as z:
            names, masks, values = z["names"], z["masks"], z["values"]
            if (z["checkpoint"]!=digest or len(names)!=658 or
                    set(names)!=old[key]["frames"].keys()):
                raise ValueError(key)
        rows = {}
        index = 0
        for name,bits in zip(names,masks,strict=True):
            road,lane,ego = np.unpackbits(bits,axis=-1)
            prob = np.zeros_like(lane,dtype=np.float32)
            end = index+int(lane.sum())
            prob[lane>0] = values[index:end]
            index = end
            frame = cv2.imread(str(ROOT/"val/images"/name))
            g = FrameGeometry.for_frame(frame,"letterbox")
            row = {}
            for phase,er,use_ego in [("tr",False,True),("er",True,True),("disabled_ego",True,False)]:
                engine = TrajectoryEngine(temporal=False,reliable_guidance=er,diagnostics=er)
                own = ego if use_ego else None
                data = g.source_trajectory(engine.process_frame(road,lane,own,prob))
                data.update(guidance_status(data))
                d = decision(data,g,road,own)
                if d["x"] is not None and name.startswith("bdd"):
                    for kind,folder in [("road","masks_drivable"),("ego","masks_ego")]:
                        m = cv2.imread(str(ROOT/"val"/folder/name),0)
                        d[kind+"_hit"] = bool(m[round(d["y"]),round(d["x"])]>127)
                if phase=="tr":
                    ref = old[key]["frames"][name]
                    if ref["mode"]!=d["mode"] or any(
                            (ref.get(k) is None)!=(d[k] is None) or
                            d[k] is not None and round(ref[k])!=round(d[k]) for k in ("x","y")):
                        raise ValueError((name,key,"baseline"))
                    for k in ("road_hit","ego_hit"):
                        if k in d and d[k]!=ref[k]:
                            raise ValueError((name,key,k))
                elif phase=="er":
                    out = hud.draw_hud(frame,road,lane,data,fps=0.,ego_mask=ego)
                    if out.shape!=frame.shape or out.dtype!=frame.dtype:
                        raise ValueError("HUD geometry")
                    if d["x"] is None and data["offset_status"]!="unavailable":
                        raise ValueError("Stale HUD")
                    d["trace"] = data["diagnostics"]
                elif d["mode"]=="EGO_LANE_FALLBACK":
                    raise ValueError("Ego disabled")
                row[phase] = d
            rows[str(name)] = row
        if index!=len(values):
            raise ValueError("Extra probabilities")
        with (dest/(key+".json")).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(key,len(rows),Counter(d["er"]["mode"] for d in rows.values()),flush=True)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    evaluate(parser.parse_args().dest)
