"""Run from project/. Compare O4/O5 with pinned pre-edit sources and V3 caches."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

from twin.src.o1_latency import CLIP, ORDER, SHA
from twin.src.v3_capture import decision
from src.infer import FrameGeometry, HUDVisualizer, TrajectoryEngine, guidance_status
from src.infer import ADASInferencePipeline
from src.utils.benchmarking import DEFAULT_IMAGES, checkpoint_identity, image_paths
from src.utils.inference_options import inference_threads

REFERENCE = Path("outputs/o45/reference")
HASHES = {
    "fallback": "c5c4aadbd689d882d248abe797d44e025bc702b77db94c32768c566afaeb21c8",
    "guidance": "295bdba3b28a3312ac8f4761164bf14891de60631c518ebcb9f52b901d64b297",
    "infer": "bb0ba6354f8b1d508fb77dfb05da5b4498f8bf375cab8d7a84f3169985f57d0a",
    "trajectory": "cb1de0504e94f109b6b62ae5b54b881cf607d8d40ceed790905f9db17459b934",
}


def originals():
    for name, expected in HASHES.items():
        if sha256((REFERENCE / (name+".py")).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    package = ModuleType("src.o45_reference")
    package.__path__ = [str(REFERENCE.resolve())]
    sys.modules[package.__name__] = package
    return (importlib.import_module(".trajectory", package.__name__).TrajectoryEngine,
            importlib.import_module(".infer", package.__name__).HUDVisualizer)


def inputs(model, clip, ref):
    with np.load(Path("outputs/tr/inputs")/f"{model}_{Path(clip).stem}.npz", allow_pickle=False) as z:
        if z["checkpoint"] != SHA[model] or z["source"] != ref["sha256"]:
            raise ValueError(clip)
        masks, values, width = z["masks"], z["values"], int(z["width"])
    pos = 0
    for bits in masks:
        road, lane, ego = np.unpackbits(bits, axis=-1, count=width)
        end = pos + int(lane.sum())
        prob = np.zeros_like(lane, dtype=np.float32)
        prob[lane>0] = values[pos:end]
        pos = end
        yield road, lane, ego, prob
    if pos != len(values):
        raise ValueError(clip)


def paired(tag, refs, previous):
    model, policy = tag.split("_")
    ref = refs[CLIP.name]
    if sha256(CLIP.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError(CLIP)
    engines = [(engine(ema_alpha=.4, temporal=True, reliable_guidance=policy=="er"), hud())
               for engine, hud in (previous, (TrajectoryEngine, HUDVisualizer))]
    cap = cv2.VideoCapture(str(CLIP))
    rows = []
    try:
        for i, (args, expected) in enumerate(zip(inputs(model, CLIP.name, ref), ref["frames"], strict=True)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(i)
            g = FrameGeometry.for_frame(frame, "letterbox")
            road, lane, ego = map(g.source_mask, args[:3])
            results = {}
            row = dict(frame=i)
            for j in (i%2, 1-i%2):
                engine, hud = engines[j]
                start = perf_counter_ns()
                data = engine.process_frame(*args)
                trajectory = (perf_counter_ns()-start)/1e6
                data = g.source_trajectory(data)
                data.update(guidance_status(data))
                start = perf_counter_ns()
                rendered = hud.draw_hud(frame, road, lane, data, fps=25., ego_mask=ego)
                row["new" if j else "old"] = dict(trajectory=trajectory, hud=(perf_counter_ns()-start)/1e6)
                results[j] = data, rendered
            np.testing.assert_equal(results[0][0], results[1][0], err_msg=f"{tag} {i}")
            if not np.array_equal(results[0][1], results[1][1]):
                raise ValueError((tag, i, "HUD pixels"))
            data = results[1][0]
            if (data["mode"],data["direction"],data["offset_normalized"]) != tuple(
                    expected["production"][k] for k in ("mode","direction","offset")):
                raise ValueError((tag, i, "V3"))
            rows.append(row)
    finally:
        cap.release()
    return rows


def replay(tag, refs):
    model, policy = tag.split("_")
    counts = {}
    for clip, ref in refs.items():
        engine = None
        for i, (args, old) in enumerate(zip(inputs(model, clip, ref), ref["frames"], strict=True)):
            road, _, ego, _ = args
            if engine is None:
                size = road.shape[::-1]
                engine = TrajectoryEngine(size, .4, temporal=True, reliable_guidance=policy=="er")
                capture = json.loads((Path("outputs/lr6/video")/(Path(clip).stem+".json")).read_text())
                if capture["sha256"] != ref["sha256"]:
                    raise ValueError(clip)
                g = FrameGeometry.for_frame(np.empty((*capture["size"][::-1],3),np.uint8), "letterbox")
                if g.content_size != size:
                    raise ValueError(clip)
            data = engine.process_frame(*args)
            result = decision(g.source_trajectory(data), g, road, ego)
            result.update(blocked=data["ema_blocked"], deferred=data["lane_deferred"])
            for k, v in result.items():
                expected = old["production"][k]
                if v != expected:
                    raise ValueError((tag,clip,i,k,v,expected))
        counts[clip] = len(ref["frames"])
    return counts


def stills(folder, previous):
    paths = image_paths(DEFAULT_IMAGES, 658)
    if len(paths) != 658:
        raise ValueError("Expected 658 validation images")
    for model in SHA:
        weights = None if model == "A" else Path("twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth")
        path, _ = checkpoint_identity(SimpleNamespace(arch="auto", weights=weights, expected_sha256=SHA[model]))
        pipe = ADASInferencePipeline(device="cuda", weights_path=path)
        renderers = [previous[1](), HUDVisualizer()]
        results = []
        for image in paths:
            frame = cv2.imread(str(image))
            pred = pipe.predict(frame)
            g = pred.geometry
            masks = (pred.road_mask, pred.lane_mask, pred.constrained_ego_mask)
            road, lane, ego = map(g.source_mask, masks)
            args = tuple(map(g.content, (*masks, pred.lane_prob)))
            for er in (False, True):
                pair = []
                for engine, hud in zip((previous[0], TrajectoryEngine), renderers, strict=True):
                    e = engine(g.content_size, temporal=False, reliable_guidance=er, diagnostics=True)
                    data = g.source_trajectory(e.process_frame(*args))
                    data.update(guidance_status(data))
                    rendered = hud.draw_hud(frame, road, lane, data, fps=25., ego_mask=ego)
                    pair.append((data, rendered))
                np.testing.assert_equal(pair[0][0], pair[1][0], err_msg=image.name)
                if not np.array_equal(pair[0][1], pair[1][1]):
                    raise ValueError(model, image.name, er)
                results.append(dict(image=image.name, er=er, mode=data["mode"]))
        (folder/f"{model}.json").write_text(json.dumps(results))
        print(model, len(results), "exact still comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true")
    mode.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    previous = originals() if args.paired or args.stills else None
    args.folder.mkdir(parents=True, exist_ok=False)
    if args.stills:
        with inference_threads(1, "cuda"):
            stills(args.folder, previous)
        sys.exit(0)
    for name in ORDER:
        refs = json.loads(Path(f"outputs/v_er/{name}.json").read_text())
        result = paired(name, refs, previous) if args.paired else replay(name, refs)
        (args.folder/f"{name}.json").write_text(json.dumps(result, allow_nan=False))
        print(name, len(result) if args.paired else sum(result.values()), flush=True)
