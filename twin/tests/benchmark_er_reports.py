"""Opt-in checks on the B1–B7 reports and the frozen V3 decisions, from project/."""
import hashlib
import json
from pathlib import Path
from statistics import fmean, quantiles
import sys
import unittest


ROOT = Path("outputs/b_er_ac")
CHECKPOINTS = {
    "A": (5480, "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6"),
    "LR5": (4932, "a9cbad155f841563a92884938d8d5b42ece9ce73dc4ff2fd6d5bf057fb168995"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Reports(unittest.TestCase):
    def check_times(self, values, summary):
        self.assertGreaterEqual(min(values), 0)
        cuts = quantiles(values, n=100, method="inclusive")
        for k, i in (("median", 50), ("p95", 95), ("p99", 99)):
            self.assertAlmostEqual(cuts[i-1], summary[k])

    def check_memory(self, phase):
        memory = phase["memory"]
        self.assertGreaterEqual(len(memory["samples"]), 2)
        for k, stats in memory["summary_bytes"].items():
            values = [sample["bytes"][k] for sample in memory["samples"]]
            self.assertEqual((values[0], max(values), values[-1]), (stats["start"], stats["max"], stats["end"]))
            if k in ("allocated", "reserved"):
                self.assertGreaterEqual(memory["allocator_peak_bytes"][k], max(values))

    def report(self, model, tag, n):
        data = read(ROOT / (tag + ".json"))
        power = read(ROOT / (tag + "_power.json"))
        self.assertGreater(len(power), 2)
        self.assertTrue(all(r["ac"] for r in power))
        self.assertEqual(data["environment"]["power"], "AC")
        meta = data["checkpoint"]
        self.assertEqual((meta["update"], meta["sha256"]), CHECKPOINTS[model])
        env = data["environment"]
        self.assertEqual((env["device"], env["precision"], env["batch_size"]), ("cuda", "FP32", 1))
        self.assertEqual((data["resize_mode"], data["warmup_frames"]), ("letterbox", 10))
        for phase in data.get("passes", {"still": data}).values():
            rows = phase["frame_ms"]
            self.assertEqual((len(rows), phase["frame_count"]), (n, n))
            self.check_memory(phase)
            for k, mean in phase["mean_ms"].items():
                values = [r[k] for r in rows]
                self.assertAlmostEqual(fmean(values), mean)
                self.check_times(values, phase["percentiles_ms"][k])
        return data

    def test_stills(self):
        inputs = []
        for model in CHECKPOINTS:
            data = self.report(model, "checkpoint_" + model, 128)
            inputs.append([r["input"] for r in data["frame_ms"]])
            resident = data["sustained"]
            self.check_memory(resident)
            self.assertEqual((resident["iterations_per_repeat"], len(resident["repeat_ms_per_frame"])), (50, 3))
            self.assertAlmostEqual(resident["fps"], 1000 / fmean(resident["repeat_ms_per_frame"]))
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(len(set(inputs[0])), 128)

    def test_video(self):
        for model in CHECKPOINTS:
            for er in (False, True):
                tag = model + ("_er" if er else "_tr")
                with self.subTest(tag=tag):
                    data = self.report(model, tag, 251)
                    clip = Path(data["source"])
                    self.assertEqual(hashlib.sha256(clip.read_bytes()).hexdigest(),
                                     "e91ddd5dcae65c2570bb2ee72d9b268c296f6893bf3eb68e7976b843e0e53a47")
                    reference = read(Path("outputs/v_er") / (tag + ".json"))[clip.name]["frames"]
                    self.assertEqual((data["er_guidance"], data["smooth"], data["use_ego"]), (er, .4, True))
                    self.assertEqual(data["thresholds"], dict(road=.5, lane=.5, ego=.5))
                    passes = data["passes"]
                    self.assertEqual(set(passes), {"headless", "hud", "video"})
                    self.assertGreater(passes["video"]["verification_ms"], 0)
                    self.assertGreater(passes["video"]["bytes_written"], 0)
                    for name, phase in passes.items():
                        self.assertEqual((phase["size"], phase["source_fps"]), ([1280, 720], 25))
                        self.assertAlmostEqual(phase["fps"], 251000 / phase["wall_ms"])
                        totals = [r["frame_total"] for r in phase["frame_ms"]]
                        self.check_times(totals, phase["frame_latency_ms"])
                        self.assertLessEqual(sum(totals), phase["wall_ms"])
                        self.assertEqual(sum(v > 40 for v in totals), phase["over_budget_frames"])
                        for row, ref in zip(phase["frame_ms"], reference, strict=True):
                            self.assertEqual(row["frame"], ref["frame"])
                            self.assertAlmostEqual(sum(row["trajectory_detail"].values()), row["trajectory"])
                            prod = ref["production"]
                            self.assertEqual((row["mode"], row["direction"], row["offset_normalized"]),
                                             (prod["mode"], prod["direction"], prod["offset"]),
                                             (tag, name, row["frame"]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ROOT = Path(sys.argv.pop(1))
    unittest.main()
