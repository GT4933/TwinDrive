"""H1–H5 local regression for A and LR5. Run from project/ with ER6 artifacts."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.src.er6_stills import MODELS_ER
from twin.src.tr_capture import CACHE, catalog
from twin.src.lr6_compare import trio, load
from twin.src.v3_capture import decision, TrajectoryEngine
from twin.tests.hc6_validation import ALT, VAL, MANIFEST_SHA, ObservedPipeline, digest
from src.utils.camera_geometry import CameraGeometry
from src.utils.frame_geometry import FrameGeometry
from src.utils.hud_status import guidance_status, offset_label

ER = Path("outputs/er6")
DEFAULT = CameraGeometry()
SHIFT = CameraGeometry(camera_center_x=297.25,horizon_y=126,lane_width_bottom_px=230,
                       nominal_lane_width_cm=350)
FIELDS = ("mode","direction","camera_center_x","lane_center_x","ref_y","offset_normalized",
          "offset_source","measurement_width_px","offset_px","offset_cm","offset_status",
          "guidance_confidence","guidance_source","guidance_detail","guidance_rejection",
          "offset_unavailable_reason","calibration_status")
TITLES = {"EGO_LANE_FALLBACK":"Ego fallback","UNMARKED_CORRIDOR_FALLBACK":"Road fallback",
          "DRIVABLE_AREA_ONLY":"Road only","NO_DETECTION":"No detection"}


def equal(a,b):
    if a==b:
        return
    if a is None or b is None or not isinstance(a,(float,np.floating)) or not math.isclose(a,b,abs_tol=1e-6):
        raise AssertionError((a,b))


def check(data, profile, g, road, ego, ref=None):
    d = decision(data,g,road,ego)
    if ref is not None:
        for k in ("mode","direction","offset","x","y","reason","veto"):
            # A archived still coordinates may be rounded.
            if k in ref:
                equal(d[k],ref[k])
    w,h = g.content_size
    sw,sh = g.source_size
    axis = w//2 if profile.camera_center_x is None else (profile.camera_center_x+.5)*w/640-.5
    equal(data["camera_center_x"],(axis+.5)*sw/w-.5)
    equal(data["calibration_status"],"uncalibrated")
    mode, src = data["mode"],data["offset_source"]
    cm,px = data["offset_cm"],data["offset_px"]
    width = data["measurement_width_px"]
    active = d["x"] is not None
    status = "estimated" if cm is not None else "pixel_only" if active else "unavailable"
    tier = "none" if not active else "moderate" if cm is not None and src=="paired" else "low"
    equal(data["offset_status"],status)
    equal(data["guidance_confidence"],tier)
    equal(data["guidance_source"],TITLES.get(mode,"Two boundaries" if src=="paired" else "One boundary"))
    label = offset_label(data)
    if not data["guidance_detail"] or "measured" in label.lower():
        raise AssertionError(data)
    if not active:
        equal(label,"Guidance unavailable")
        for k in ("left_x","left_y","right_x","right_y","offset_source","measurement_width_px"):
            if data[k] is not None:
                raise AssertionError(k)
        if data["guidance_rejection"] and data["guidance_detail"]=="No supported target":
            raise AssertionError(data["guidance_rejection"])
        return
    equal(px,data["lane_center_x"]-data["camera_center_x"])
    horizon = h*profile.horizon_y/360
    raw = (d["y"]-horizon)/(h-1-horizon)
    scale = min(1.,max(.15,raw))
    nominal = profile.lane_width_bottom_px*sw/640*scale
    normalized = px*2/nominal
    equal(data["offset_normalized"],normalized)
    equal(data["direction"],"CENTER" if abs(normalized)<=.08+1e-12 else
          "RIGHT" if normalized>0 else "LEFT")
    if mode!="LANE_GUIDANCE":
        equal(src,"ego_centroid" if mode=="EGO_LANE_FALLBACK" else "road_centroid")
        equal(data["offset_unavailable_reason"],"region_centroid")
    if cm is None:
        equal(width,None)
        if not data["offset_unavailable_reason"] or not label.startswith("Target "):
            raise AssertionError(label)
        if src=="nominal" and raw>=profile.min_measurement_scale+1e-9:
            raise AssertionError("Missing nominal estimate")
    else:
        if (src not in ("nominal","paired","recent_pair") or raw+1e-9<profile.min_measurement_scale
                or width<=0 or not label.startswith("Est. ")):
            raise AssertionError((src,raw,width,label))
        equal(data["offset_unavailable_reason"],None)
        if src!="paired":
            equal(width,nominal*(data["width_ratio"] if src=="recent_pair" else 1.))
        equal(cm,abs(px)*profile.nominal_lane_width_cm/width)


def pair(base,alt):
    for k in ("mode","direction","offset_px","offset_normalized","offset_source","lane_center_x",
              "ref_y","width_source","width_ratio","lane_rejection","guidance_rejection"):
        equal(alt[k],base[k])
    if alt["offset_cm"] is not None:
        equal(alt["offset_cm"],.8*base["offset_cm"])
        equal(alt["measurement_width_px"],base["measurement_width_px"])
    elif base["offset_cm"] is not None and alt["offset_unavailable_reason"] not in (
            "outside_measurement_region","unmeasurable_prior_pair"):
        raise AssertionError("Unexpected loss of estimate")


def render_data(engine,g,inputs):
    data = g.source_trajectory(engine.process_frame(*inputs))
    data.update(guidance_status(data))
    return data


def videos(key,er,digest_value,ego_off=False):
    entries = catalog()
    if len({e["clip"] for e in entries})!=22:
        raise ValueError("Missing clip")
    for entry in entries:
        clip = entry["clip"]
        if ego_off and clip not in ("challenge.mp4","solidWhiteRight.mp4","solidYellowLeft.mp4"):
            continue
        ref = trio(entry)[key]
        stem = key+"_"+Path(clip).stem
        expected = (load(ER/"final_video"/(stem+".json")) if er else
                    [r["production"] for r in ref["frames"]])
        with np.load(CACHE/(stem+".npz"),allow_pickle=False) as z:
            if z["source"]!=entry["sha256"] or z["checkpoint"]!=digest_value:
                raise ValueError(stem)
            masks,values,width = z["masks"],z["values"],int(z["width"])
        g = FrameGeometry.for_frame(np.empty((*ref["size"][::-1],3),np.uint8),"letterbox")
        if g.content_size!=(width,masks.shape[2]) or len(expected)!=int(entry["frames"]):
            raise ValueError(stem)
        engines = [TrajectoryEngine(g.content_size,.4,camera_geometry=p,reliable_guidance=er)
                   for p in (DEFAULT,ALT)]
        start = 0
        for i,(bits,old) in enumerate(zip(masks,expected,strict=True)):
            road,lane,ego = np.unpackbits(bits,axis=-1,count=width)
            if ego_off:
                ego = None
            prob = np.zeros_like(lane,dtype=np.float32)
            end = start+int(lane.sum())
            prob[lane>0] = values[start:end]
            start = end
            results = [render_data(e,g,(road,lane,ego,prob)) for e in engines]
            for data,profile in zip(results,(DEFAULT,ALT)):
                if ego_off and data["mode"]=="EGO_LANE_FALLBACK":
                    raise AssertionError("Unexpected ego fallback")
                check(data,profile,g,road,ego,None if ego_off else old)
            pair(*results)
            yield clip,i,results
        equal(start,len(values))
        print(stem,flush=True)


def stills(key,er,path,folder):
    records = load(ER/"final_stills"/(key+".json"))
    files = sorted((VAL/"images").glob("*.png"))
    if len(files)!=658 or {f.name for f in files}!=records.keys():
        raise ValueError("Unexpected population")
    pipe = ObservedPipeline(weights_path=path,temporal=False,use_ego=True,reliable_guidance=er)
    other = TrajectoryEngine(camera_geometry=ALT,temporal=False,reliable_guidance=er)
    seen = set()
    for f in files:
        image = cv2.imread(str(f))
        hud,d,_ = pipe.process_image(image)
        p = pipe.last
        if hud.shape!=image.shape or hud.dtype!=np.uint8 or np.array_equal(image,hud):
            raise AssertionError(f)
        inputs = p.road_mask,p.lane_mask,p.constrained_ego_mask,p.lane_prob
        alt = render_data(other,p.geometry,inputs)
        for data,profile in zip((d,alt),(DEFAULT,ALT)):
            check(data,profile,p.geometry,inputs[0],inputs[2],records[f.name]["er" if er else "tr"])
        pair(d,alt)
        label = d["guidance_rejection"] or d["offset_source"] or d["mode"]
        if label not in seen:
            if not cv2.imwrite(str(folder/(label+".png")),hud):
                raise OSError(label)
            seen.add(label)
        yield f.name,0,[d,alt]
    for mode in ("letterbox","stretch"):
        pipe = ObservedPipeline(weights_path=path,temporal=False,use_ego=True,reliable_guidance=er,
                                resize_mode=mode,camera_geometry=SHIFT)
        for size in ((801,601),(1280,720),(360,640),(1024,320)):
            for f in files[::99]:
                image = cv2.resize(cv2.imread(str(f)),size)
                hud,d,_ = pipe.process_image(image)
                p = pipe.last
                g = p.geometry
                equal(hud.shape,image.shape)
                check(d,SHIFT,g,g.content(p.road_mask),g.content(p.constrained_ego_mask))
                yield f"{mode}_{size[0]}x{size[1]}_{f.name}",0,[d]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("kind",choices=("video","stills","ego_off"))
    parser.add_argument("key",choices=("LR5","A"))
    parser.add_argument("--er",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    path,sha = MODELS_ER[args.key]
    equal(digest(path),sha)
    equal(digest(VAL.parent/"manifest.json"),MANIFEST_SHA)
    folder = args.dest/(args.kind+"_"+args.key+("_er" if args.er else "_tr"))
    folder.mkdir(parents=True,exist_ok=False)
    counts = {p:Counter() for p in ("default","alternate","shift")}
    records = (videos(args.key,args.er,sha,args.kind=="ego_off") if args.kind!="stills" else
               stills(args.key,args.er,path,folder))
    with (folder/"checks.csv").open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name","frame","profile",*FIELDS])
        for name,i,results in records:
            for data,profile in zip(results,("default","alternate") if len(results)==2 else ("shift",)):
                writer.writerow([name,i,profile,*(data[k] for k in FIELDS)])
                counts[profile].update(["total",data["offset_status"],data["guidance_confidence"],data["mode"]])
    expected = {"video":6496,"stills":658,"ego_off":1153}[args.kind]
    for p in ("default","alternate"):
        equal(counts[p]["total"],expected)
    equal(counts["shift"]["total"],56 if args.kind=="stills" else 0)
    equal(digest(path),sha)
    (folder/"summary.json").write_text(json.dumps(counts,indent=2))
    print(counts)


if __name__=="__main__":
    main()
