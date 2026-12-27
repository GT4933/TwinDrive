"""Independently validate O2/O3 trial summaries and V3 parity from project/."""
import csv
import json
from pathlib import Path
from statistics import fmean, quantiles, median
import unittest


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Reports(unittest.TestCase):
    tags = ("A_tr", "A_er", "LR5_tr", "LR5_er")

    def test_passes(self):
        rows = []
        for tag in self.tags:
            ref = read(Path("outputs/v_er") / (tag+".json"))["challenge.mp4"]
            for group, threads in (("before", 1), ("after", 1), ("after", 2), ("after", 4), ("after", 10)):
                d = read(Path("outputs/o23_"+group) / f"{threads}_{tag}.json")
                env = d["environment"]
                self.assertEqual(d["tag"], tag)
                self.assertEqual(d["checkpoint"]["sha256"], ref["checkpoint"])
                self.assertEqual((env["torch_threads"], env["device"], env["precision"], env["power"]),
                                 (threads, "cuda", "FP32", "AC"))
                self.assertEqual(set(d["passes"]), {"headless", "hud", "video"})
                self.assertGreater(d["passes"]["video"]["verification_ms"], 0)
                for mode, p in d["passes"].items():
                    self.assertEqual((p["size"], p["source_fps"], p["frame_count"]), ([1280,720], 25, 251))
                    self.assertAlmostEqual(p["fps"], 251000/p["wall_ms"])
                    frames = p["frame_ms"]
                    times = [f["frame_total"] for f in frames]
                    self.assertLessEqual(sum(times), p["wall_ms"])
                    self.assertEqual(p["over_budget_frames"], sum(t>40 for t in times))
                    cuts = quantiles(times, n=100, method="inclusive")
                    for k, i in (("median",49), ("p95",94), ("p99",98)):
                        self.assertAlmostEqual(cuts[i], p["frame_latency_ms"][k])
                    for k, value in p["mean_ms"].items():
                        self.assertAlmostEqual(value, fmean(f[k] for f in frames))
                    for f, old in zip(frames, ref["frames"], strict=True):
                        target = old["production"]
                        self.assertEqual((f["frame"], f["mode"], f["direction"], f["offset_normalized"]),
                                         (old["frame"], target["mode"], target["direction"], target["offset"]))
                    rows.append(dict(group=group, threads=threads, tag=tag, mode=mode,
                                     fps=p["fps"], missed=p["over_budget_frames"], **p["frame_latency_ms"],
                                     **p["mean_ms"]))
        with Path("outputs/o23_after/summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)

    def test_pairs(self):
        records = []
        for tag in self.tags:
            trial = read(Path("outputs/o23_pairs") / (tag+".json"))
            self.assertEqual([row["frame"] for row in trial], list(range(100)))
            records.extend(trial)
        for key in ("input_ms", "probabilities_ms"):
            for name in ("old", "new"):
                times = [r[key][name] for r in records]
                self.assertTrue(all(t>0 for t in times))
                print(key, name, "median", median(times), "mean", fmean(times))

    def test_crossover(self):
        from itertools import permutations
        totals = dict.fromkeys(("old", "one", "four"), 0.)
        for tag in self.tags:
            trial = read(Path("outputs/o23_crossover") / (tag+".json"))
            expected = [(key, i) for block, order in enumerate(permutations(totals))
                        for key in order for i in range(8*block, 8*block+8)]
            self.assertEqual([(r["variant"], r["frame"]) for r in trial], expected)
            for r in trial:
                self.assertGreater(r["ms"], 0)
                totals[r["variant"]] += r["ms"]
        print("Matched HUD FPS", {key:192000/ms for key, ms in totals.items()})
