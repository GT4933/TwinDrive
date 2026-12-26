"""Offline G7 paired audit. Run from project with python -B -m twin.tests.g7_audit OUTPUT."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from twin.src.postprocess.trajectory import TrajectoryEngine

LANE = "LANE_GUIDANCE"
EGO = "EGO_LANE_FALLBACK"
ROAD = "UNMARKED_CORRIDOR_FALLBACK"


class Previous(TrajectoryEngine):
    """Reconstruct G4 at 640x360 using unchanged boundary selection, without smoothing."""
    def _corridor(self, road, x, y):
        return road, None

    def _conflicting_region(self, *args):
        return False

    def _lane_target(self, fits, road):
        if not fits:
            return None, "no_boundary"
        y = min(f[2] for f in fits.values())
        x = np.mean([f[0](y) for f in fits.values()])
        if len(fits) == 1:
            x += (1 if "left" in fits else -1) * 125 * self._perspective_scale(y)
        return (float(x), y, None), None

    def _valid_target(self, x, y, component):
        distance = abs(x - self.cam_center_x)
        return (0 <= round(x) < self.W and component[round(y), round(x)]
                and distance <= .2 * self.W and distance * 1.5 / self._perspective_scale(y) < 450)


def measure(engine, road, lane, prob, ego, truth, rg, void, bdd):
    data = engine.process_frame(road, lane, ego, prob)
    mode = data["mode"]
    reject = data["fallback_rejections"]
    x, y = data["lane_center_x"], data["ref_y"]
    row = dict(mode=mode, reason=data["lane_rejection"], veto=data["guidance_rejection"],
               width_source=data["width_source"], width_ratio=data["width_ratio"], ego_reason=reject.get("ego"),
               road_reason=reject.get("road"), x=x, y=y, offset=data["offset_cm"],
               normalized=data["offset_normalized"], source=data["offset_source"],
               measurement_width=data["measurement_width_px"], unavailable=data["offset_unavailable_reason"],
               direction=data["direction"], hit=None, road_hit=None, error=None,
               sides=sum(data[k+"_x"] is not None for k in ("left","right")) if mode == LANE else 0)
    if x is None:
        assert mode in ("DRIVABLE_AREA_ONLY", "NO_DETECTION")
        assert all(data[k] is None for k in ("left_x", "right_x", "offset_cm", "ref_y"))
        assert data["direction"] == "UNKNOWN"
        return row
    assert np.isfinite([x, y, data["offset_px"], data["offset_normalized"]]).all()
    if data["offset_cm"] is not None:
        assert mode == LANE and np.isclose(data["offset_cm"], abs(data["offset_px"]) * 375 / data["measurement_width_px"])
    else:
        assert data["offset_unavailable_reason"] in ("region_centroid", "unstable_pair", "region_edges")
    x, y = round(x), round(y)
    assert 0 <= x < 640 and 0 <= y < 360
    if not isinstance(engine, Previous):
        assert road[y,x] and abs(data["offset_normalized"]) <= (engine.MAX_OFFSET_HALF_WIDTHS if mode == LANE else 1.5)
        assert mode != EGO or (ego is not None and ego[y,x])
        assert (mode == LANE) == (data["lane_rejection"] is None)
        expected = "CENTER" if abs(data["offset_normalized"]) <= .08 + 1e-12 else ("RIGHT" if row["x"] > 320 else "LEFT")
        assert data["direction"] == expected
    if not void[y,x]:
        row["road_hit"] = int(rg[y,x])
    if bdd:
        row["hit"] = int(truth[y,x])
        if truth[y].any():
            row["error"] = abs(float(np.flatnonzero(truth[y]).mean()) - row["x"])
    return row


def replay(root, source=None):
    source = source or root
    names = json.loads((source / "names.json").read_text())
    assert len(names) == 658
    with (root / "frames.csv").open("x", newline="") as f:
        writer = None
        for model, road_t, lane_t in [("A",50,50), ("LF2",50,50), ("LF2",64,35)]:
            for i, (name, (domain, group)) in enumerate(names):
                with np.load(source / "cache" / f"{model}_{i}.npz") as z:
                    m = np.unpackbits(z["masks"], axis=-1)
                    prob = np.zeros((360,640), np.float32)
                    prob.ravel()[z["idx"]] = z["p"]
                road = m[int(road_t == 64)]
                lane = prob > lane_t / 100
                bdd = domain == "bdd"
                values = dict(model=model, lane=lane_t, index=i, name=name, domain=domain,
                              group=group, empty=int(not m[3].any()) if bdd else None)
                variants = [("old",Previous(),2), ("old_off",Previous(),None),
                            ("on",TrajectoryEngine(),2), ("off",TrajectoryEngine(),None)]
                if bdd:
                    relaxed = TrajectoryEngine()
                    relaxed.MAX_OFFSET_HALF_WIDTHS = 1.
                    variants.extend([("wide",relaxed,2), ("strict",TrajectoryEngine(),6)])
                results = {}
                for label, engine, head in variants:
                    mask = None if head is None else road & m[head]
                    results[label] = measure(engine, road, lane, prob, mask, *m[3:6], bdd)
                    values.update({label+"_"+k:v for k,v in results[label].items()})
                recovered = any(results[k]["width_source"] in ("ego_edges","road_edges") for k in ("on","off"))
                assert recovered or results["on"]["mode"] == EGO or results["on"]["veto"] or results["off"]["veto"] or (
                    results["on"]["mode"] == results["off"]["mode"]
                    and results["on"]["x"] == results["off"]["x"]
                    and results["on"]["y"] == results["off"]["y"])
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(values))
                    writer.writeheader()
                writer.writerow(values)
                if i % 160 == 0:
                    print(model, lane_t, i, flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
