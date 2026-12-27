"""Verify and summarize saved O1 trials. Run via python -m twin.tests.o1_reports."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, quantiles
import unittest

BASE = Path("outputs/o1")
CONTROL = Path("outputs/o1_threads")
PAIRED = Path("outputs/o1_paired")
TAGS = ("A_tr", "LR5_er", "LR5_tr", "A_er")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(data):
    v, s = data["video"], data["samples"]
    a, b = s[0], s[-1]
    cores = (b["process"] - a["process"]) / (b["t"] - a["t"])
    busy = a["cores"] * (1 - (b["idle"] - a["idle"]) / (b["total"] - a["total"]))
    return dict(threads=data["environment"]["torch_threads"], fps=v["fps"], **v["frame_latency_ms"],
                **v["mean_ms"], missed=v["over_budget_frames"], cpu_cores=cores, other_cores=busy-cores,
                readings=len(s), temp_max=max(x["temp"] for x in s),
                thermal=sum(bool(x["reasons"] & 0x60) for x in s),
                power_cap=sum(bool(x["reasons"] & 4) for x in s),
                probe_pct=100*sum(x["overhead_ms"] for x in s[1:])/v["wall_ms"],
                **{k:fmean(x[k] for x in s) for k in ("gpu", "watts", "temp", "mhz", "blend_ms")})


class LatencyReports(unittest.TestCase):
    def test_replay(self):
        for model in ("A", "LR5"):
            rows = read(PAIRED/f"{model}.json")
            self.assertEqual([(r["rep"], r["frame"]) for r in rows],
                             [(i, j) for i in range(2) for j in range(251)])
            self.assertTrue(all(isfinite(r[k]) and r[k] > 0 for r in rows for k in ("tr", "er")))
            print(model, "paired ER minus TR (ms)", fmean(r["er"]-r["tr"] for r in rows))

    def test_trials(self):
        rows = []
        for folder in (BASE, CONTROL):
            cases = [(str(i), tag) for i, order in enumerate((TAGS, TAGS[::-1]), 1) for tag in order]
            if folder == CONTROL:
                cases = [("before", "A_tr"), *cases, ("after", "A_tr")]
            last = 0
            for run, tag in cases:
                d = read(folder / f"{run}_{tag}.json")
                v, s = d["video"], d["samples"]
                ref = read(Path("outputs/v_er") / (tag+".json"))["challenge.mp4"]
                self.assertEqual((d["tag"], d["checkpoint"]["sha256"]), (tag, ref["checkpoint"]))
                self.assertEqual(d["checkpoint"]["update"], 5480 if tag.startswith("A") else 4932)
                self.assertGreater(s[0]["t"], last)
                last = d["ends"][-1]
                self.assertTrue(all(r["ac"] for r in s))
                self.assertEqual((v["frame_count"], len(d["ends"]), v["size"], v["source_fps"]),
                                 (251, 251, [1280, 720], 25))
                self.assertGreater(v["verification_ms"], 0)
                self.assertAlmostEqual(v["fps"], 251000/v["wall_ms"])
                times = [r["frame_total"] for r in v["frame_ms"]]
                self.assertEqual(v["over_budget_frames"], sum(t > 40 for t in times))
                self.assertLessEqual(sum(times), v["wall_ms"])
                q = quantiles(times, n=100, method="inclusive")
                for k, i in (("median",49), ("p95",94), ("p99",98)):
                    self.assertAlmostEqual(v["frame_latency_ms"][k], q[i])
                for k, mean in v["mean_ms"].items():
                    self.assertAlmostEqual(mean, fmean(r[k] for r in v["frame_ms"]))
                for row, old in zip(v["frame_ms"], ref["frames"], strict=True):
                    target = old["production"]
                    self.assertEqual((row["frame"], row["direction"], row["mode"], row["offset_normalized"]),
                                     (old["frame"], target["direction"], target["mode"], target["offset"]))
                result = summarize(d)
                self.assertEqual(result["threads"], 1 if folder == CONTROL and run.isdigit() else 10)
                rows.append(dict(run=run, tag=tag, **result))
        with (BASE/"summary.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--paired", type=Path, default=PAIRED)
    args = parser.parse_args()
    BASE, CONTROL, PAIRED = args.base, args.control, args.paired
    unittest.main(argv=["o1_reports"])
