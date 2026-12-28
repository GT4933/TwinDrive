"""Validate O6/O7 reports and summarize per-frame costs without summing overlapping work."""
import csv
import json
from pathlib import Path
from statistics import fmean, quantiles
import sys
import unittest


ROOT = Path("outputs/o67")
TAGS = ("A_tr","A_er","LR5_tr","LR5_er")


def read(path):
    return json.loads(path.read_text())


class IOReports(unittest.TestCase):
    def test_trials(self):
        rows = []
        for tag in TAGS:
            ref = read(Path("outputs/v_er")/(tag+".json"))["challenge.mp4"]
            for depths in ("00","10","01","11"):
                trial = read(ROOT/f"{tag}_{depths}.json")
                self.assertEqual(trial["tag"], tag)
                self.assertEqual(trial["checkpoint"]["sha256"], ref["checkpoint"])
                self.assertEqual(trial["source_hash"], ref["sha256"])
                self.assertGreater(trial["bytes_written"], 0)
                if depths == "00":
                    serial = trial["decoded"]
                    self.assertEqual(len(serial), 251)
                self.assertEqual(trial["decoded"], serial)
                env = trial["environment"]
                self.assertEqual([env[k] for k in ("power","device","precision","torch_threads")],
                                 ["AC","cuda","FP32",1])
                video = trial["video"]
                self.assertEqual((video["frame_count"],video["source_fps"],video["size"]), (251,25,[1280,720]))
                self.assertEqual((video["decode_depth"],video["encode_depth"]), tuple(map(int,depths)))
                self.assertGreater(video["verification_ms"], 0)
                self.assertAlmostEqual(video["fps"], 251000/video["wall_ms"])
                frames = video["frame_ms"]
                for row, old in zip(frames, ref["frames"], strict=True):
                    d = old["production"]
                    self.assertEqual((row["frame"],row["mode"],row["direction"],row["offset_normalized"]),
                                     (old["frame"],d["mode"],d["direction"],d["offset"]))
                    self.assertEqual("decode_queue" in row, depths[0]=="1")
                    self.assertEqual("encode_queue" in row, depths[1]=="1")
                    self.assertEqual("encode_backpressure" in row, depths[1]=="1")
                    self.assertGreater(row["write"],0)
                    self.assertGreaterEqual(row["frame_total"]+1e-5, sum(row[k] for k in video["mean_ms"]))
                times = [r["frame_total"] for r in frames]
                cuts = quantiles(times,n=100,method="inclusive")
                for k,i in (("median",49),("p95",94),("p99",98)):
                    self.assertAlmostEqual(cuts[i],video["frame_latency_ms"][k])
                self.assertEqual(sum(t>40 for t in times), video["over_budget_frames"])
                for k,m in video["mean_ms"].items():
                    self.assertAlmostEqual(fmean(r[k] for r in frames),m)
                rows.append(dict(tag=tag,decode_depth=int(depths[0]),encode_depth=int(depths[1]),
                                 fps=video["fps"],**video["frame_latency_ms"],missed=video["over_budget_frames"],
                                 peak_write_ms=max(r["write"] for r in frames),
                                 release_ms=video["writer_release_ms"], **video["mean_ms"]))
        with (ROOT/"summary.csv").open("w",newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv)>1:
        ROOT=Path(sys.argv.pop(1))
    unittest.main()
