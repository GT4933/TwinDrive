"""Record both checkpoints' FP32 masks on consecutive frames of each input clip."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from twin.tests.inference_regression import ObservedPipeline, REFERENCE, CHECKPOINT_SHA, digest
from twin.src.postprocess.trajectory import TrajectoryEngine


class FixedWidth(TrajectoryEngine):
    """Keep the R1/R2 comparison independent of R3 recovery."""
    def _single_width(self, fits, road, ego):
        return None


def capture(folder, files):
    torch.set_num_threads(1)
    lf = REFERENCE.parent.parent / "weights_v2lf_run_baseline_g3_lane_v1_seed42/best_model.pth"
    assert digest(REFERENCE)==CHECKPOINT_SHA
    assert digest(lf)=="b3115326d54aa0d574f56c5ed5c77a15ffd38b9b906523de99ee21e0d91272b7"
    folder.mkdir(exist_ok=False)
    for model,path in [("A",REFERENCE),("LF2",lf)]:
        pipeline = ObservedPipeline(weights_path=path, use_ego=True)
        for file in files:
            cap = cv2.VideoCapture(str(file))
            out = folder / (model+"_"+file.stem)
            out.mkdir()
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert cap.isOpened() and fps>0 and count>0
            records = []
            engines = [FixedWidth(ema_alpha=.4) for _ in range(2)]
            try:
                for i in range(count):
                    ok,frame = cap.read()
                    assert ok, (file,i)
                    p = pipeline.predict(frame)
                    assert p.geometry.content_size==(640,360)
                    masks = np.packbits(np.stack([p.road_mask,p.raw_ego_mask,p.ego_prob>.75]),axis=-1)
                    idx = np.flatnonzero(p.lane_mask).astype(np.int32)
                    np.savez(out/f"{i}.npz", masks=masks, idx=idx, prob=p.lane_prob.ravel()[idx])
                    baseline = []
                    for enabled,engine in enumerate(engines):
                        d = engine.process_frame(p.road_mask,p.lane_mask,p.constrained_ego_mask if enabled else None,p.lane_prob)
                        baseline.append({k:d[k] for k in ("mode","direction","offset_cm","offset_normalized",
                                                            "lane_center_x","ref_y","guidance_rejection")})
                    records.append(baseline)
                assert not cap.read()[0]
            finally:
                cap.release()
            info = dict(name=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                        model=model, fps=fps, count=count, baseline=records)
            (out/"meta.json").write_text(json.dumps(info,allow_nan=False))
            print(model,file,count,flush=True)


if __name__=="__main__":
    capture(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
