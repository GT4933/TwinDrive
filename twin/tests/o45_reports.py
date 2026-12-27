"""Check the saved O4/O5 trials against the V3 decisions and regenerate the CSV."""
import csv
import json
from pathlib import Path
from statistics import fmean, quantiles
import unittest


ROOT = Path("outputs/o45")
TAGS = ("A_tr", "A_er", "LR5_tr", "LR5_er")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


class OptimizationReports(unittest.TestCase):
    def test_stills(self):
        names = None
        for model in ("A", "LR5"):
            records = load(ROOT/"stills"/(model+".json"))
            images = {r["image"] for r in records}
            self.assertEqual(len(images), 658)
            self.assertCountEqual([(r["image"],r["er"]) for r in records],
                                  [(image, er) for image in images for er in (False, True)])
            if names is not None:
                self.assertEqual(names, images)
            names = images

    def test_paired(self):
        rows = []
        for tag in TAGS:
            data = load(ROOT/"paired"/(tag+".json"))
            self.assertEqual([r["frame"] for r in data], list(range(251)))
            rows.extend(data)
        for stage in ("trajectory", "hud"):
            for side in ("old", "new"):
                times = [r[side][stage] for r in rows]
                self.assertGreater(min(times), 0)
                print(stage, side, "mean", fmean(times), "p95", quantiles(times, n=100, method="inclusive")[94])

    def test_replays(self):
        for tag in TAGS:
            counts = load(ROOT/"replay"/(tag+".json"))
            refs = load(Path("outputs/v_er")/(tag+".json"))
            self.assertEqual(counts, {k:len(v["frames"]) for k,v in refs.items()})
            self.assertEqual((len(counts), sum(counts.values())), (22,6496))

    def test_production(self):
        rows = []
        for tag in TAGS:
            ref = load(Path("outputs/v_er")/(tag+".json"))["challenge.mp4"]
            for group in ("before","after"):
                report = load(ROOT/group/f"1_{tag}.json")
                self.assertEqual(report["checkpoint"]["sha256"], ref["checkpoint"])
                self.assertEqual(report["tag"], tag)
                env = report["environment"]
                self.assertEqual([env[k] for k in ("device","power","precision","torch_threads","batch_size")],
                                 ["cuda","AC","FP32",1,1])
                passes = report["passes"]
                self.assertEqual(set(passes), {"headless","hud","video"})
                self.assertGreater(passes["video"]["verification_ms"], 0)
                for mode, p in passes.items():
                    self.assertEqual((p["frame_count"],p["size"],p["source_fps"]), (251,[1280,720],25))
                    self.assertAlmostEqual(251000/p["wall_ms"], p["fps"])
                    for f, prev in zip(p["frame_ms"], ref["frames"], strict=True):
                        d = prev["production"]
                        self.assertEqual((f["frame"],f["mode"],f["direction"],f["offset_normalized"]),
                                         (prev["frame"],d["mode"],d["direction"],d["offset"]))
                        self.assertAlmostEqual(sum(f["trajectory_detail"].values()), f["trajectory"])
                    totals = [f["frame_total"] for f in p["frame_ms"]]
                    self.assertLessEqual(sum(totals), p["wall_ms"])
                    self.assertEqual(sum(t>40 for t in totals), p["over_budget_frames"])
                    cuts = quantiles(totals,n=100,method="inclusive")
                    for name, index in (("median",49), ("p95",94), ("p99",98)):
                        self.assertAlmostEqual(p["frame_latency_ms"][name], cuts[index])
                    for k, value in p["mean_ms"].items():
                        self.assertAlmostEqual(value, fmean(f[k] for f in p["frame_ms"]))
                    rows.append(dict(tag=tag, group=group, mode=mode, fps=p["fps"],
                                     missed=p["over_budget_frames"], **p["frame_latency_ms"], **p["mean_ms"]))
        with (ROOT/"summary.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
