"""Verify paired timings and decision traces and print the O9 tables."""
import argparse
from hashlib import sha256
from twin.tests.o45_replay import inputs as cached_inputs
import json
from pathlib import Path

import numpy as np

from twin.src.o89_benchmark import SHA, ORDER, CLIP, CLIP_SHA


def read(path):
    return json.loads(path.read_text())


def line(*cells):
    print("|", " | ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in cells), "|")


def table(header):
    line(*header.split())
    line(*["---"]*len(header.split()))


def verify(folder):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    power = 0
    jobs = {}
    still_inputs = None
    for tag in [*SHA, *ORDER]:
        model = tag.split("_")[0]
        for i, precision in enumerate(("fp32", "amp")):
            name = f"{tag}_{precision}"
            report = read(folder/(name+".json"))
            samples = read(folder/(name+"_power.json"))
            assert samples and all(x["ac"] for x in samples)
            power += len(samples)
            env = report["environment"]
            assert env["precision"] == ("FP32", "AMP-FP16")[i]
            assert env["torch_threads"] == env["opencv_threads"] == env["batch_size"] == 1
            assert report["checkpoint"]["sha256"] == SHA[model]
            jobs[name] = report
            if tag == model:
                inputs = [r["input"] for r in report["frame_ms"]]
                assert len(set(inputs)) == len(inputs) == 128
                if still_inputs is None:
                    still_inputs = inputs
                assert inputs == still_inputs
                continue
            policy = tag.split("_")[1]
            assert report["er_guidance"] == (policy=="er") and report["smooth"] == .4
            assert report["use_ego"] and set(report["thresholds"].values()) == {.5}
            ref = read(Path(f"outputs/v_er/{tag}.json"))[CLIP.name]
            assert ref["sha256"] == CLIP_SHA and ref["checkpoint"] == SHA[model]
            pairs = read(folder/"parity"/f"{model}_video.json")["rows"]
            for pair, (road, lane, ego, prob) in zip(pairs, cached_inputs(model, CLIP.name, ref), strict=True):
                digest = sha256(np.stack((road,lane,ego)).tobytes() + prob[lane>0].tobytes()).hexdigest()
                assert pair["fp32_digest"] == digest, (tag, pair["input"])
            for mode in ("headless", "hud", "video"):
                data = report["passes"][mode]
                assert data["frame_count"] == 251 and data["source_fps"] == 25
                assert data["decode_depth"] == data["encode_depth"] == 0
                assert data["size"] == [1280,720]
                assert data["memory"]["samples"]
                assert np.isclose(data["fps"],251000/data["wall_ms"])
                assert data["over_budget_frames"] == sum(r["frame_total"] > 40 for r in data["frame_ms"])
                for key, stat in data["memory"]["summary_bytes"].items():
                    values = [s["bytes"][key] for s in data["memory"]["samples"]]
                    assert stat["max"] == max(values) and stat["delta"] == values[-1]-values[0]
                for stage, mean in data["mean_ms"].items():
                    assert np.isclose(mean, np.mean([r[stage] for r in data["frame_ms"]]))
                rows = data["frame_ms"]
                np.testing.assert_allclose(list(data["frame_latency_ms"].values()),
                                           np.percentile([r["frame_total"] for r in rows], [50,95,99]))
                for row, old, pair in zip(rows, ref["frames"], pairs, strict=True):
                    fp, amp = pair[policy]
                    assert fp == old["production"], (tag, row["frame"], fp, old)
                    expected = pair[policy][i]
                    assert row["frame"] == old["frame"]
                    assert (row["mode"], row["direction"], row["offset_normalized"]) == (
                        expected["mode"], expected["direction"], expected["offset"]), (name, mode, row)
    print(power, "AC readings")
    table("Job Decode Resize Normalize Transfer Sync Forward Median P95 P99 Resident-FPS")
    for name, job in jobs.items():
        if "passes" not in job:
            line(name, *job["mean_ms"].values(), *job["percentiles_ms"]["forward"].values(), job["sustained"]["fps"])
    print()
    table("Job Pass FPS Median P95 P99 Over-40")
    for name, job in jobs.items():
        for mode, data in job.get("passes", {}).items():
            line(name, mode, data["fps"], *data["frame_latency_ms"].values(), data["over_budget_frames"])
    print()
    table("Job Decode Preprocess Forward Segmentation Trajectory Guidance Mapping HUD Write")
    for name, job in jobs.items():
        if "passes" in job:
            line(name, *job["passes"]["video"]["mean_ms"].values())
    for precision in ("fp32", "amp"):
        passes = [p for n,j in jobs.items() if n.endswith(precision) for p in j.get("passes", {}).values()]
        video = [p for p in passes if p["verification_ms"] is not None]
        print("Pooled percentiles", np.percentile([r["frame_total"] for p in video for r in p["frame_ms"]], [50,95,99]))
        print(precision, "pooled video FPS, misses", 1004000/sum(p["wall_ms"] for p in video),
              sum(p["over_budget_frames"] for p in video))
        for key in ("process_rss", "system_used", "device_used", "allocated", "reserved"):
            stats = [p["memory"]["summary_bytes"][key] for p in passes]
            peak = max(p["memory"]["allocator_peak_bytes"].get(key, s["max"]) for p,s in zip(passes, stats))
            print(key, peak/2**20, max(s["delta"] for s in stats)/2**20)
    print()
    table("Model Set Head Logit-MAE Logit-max Prob-MAE Prob-max Flips IoU-%")
    groups = {}
    for model in SHA:
        for group, count in (("still",658), ("video",251)):
            data = read(folder/"parity"/f"{model}_{group}.json")
            rows = data["rows"]
            assert data["checkpoint"]["sha256"] == SHA[model]
            assert len(rows) == len(set(r["input"] for r in rows)) == count
            if group == "still":
                old = read(Path(f"outputs/o45/stills/{model}.json"))
                assert old == [dict(image=r["input"], er=k=="er", mode=r[k][0]["mode"])
                               for r in rows for k in ("tr","er")]
            groups[model,group] = rows
            pixels = sum(r["pixels"] for r in rows)
            for head in ("road","lane","ego"):
                values = [r[head] for r in rows]
                errors = []
                for key in ("logits","prob"):
                    errors += [format(sum(v[key]["total"] for v in values)/pixels, ".6f"),
                               format(max(v[key]["max"] for v in values), ".6f")]
                flips = sum(v["flips"] for v in values)
                line(model, group, head, *errors, flips, format(100*(1-flips/sum(v["union"] for v in values)), ".4f"))
    print()
    table("Model Set Policy Mode Direction Gained Lost Offset-changes P95-abs Max-abs")
    for (model, group), rows in groups.items():
        for policy in ("tr","er"):
            pairs = [r[policy] for r in rows]
            counts = [sum(a[k]!=b[k] for a,b in pairs) for k in ("mode","direction")]
            gained = sum(a["offset"] is None and b["offset"] is not None for a,b in pairs)
            lost = sum(b["offset"] is None and a["offset"] is not None for a,b in pairs)
            delta = [abs(a["offset"]-b["offset"]) for a,b in pairs if None not in (a["offset"],b["offset"])]
            line(model,group,policy,*counts,gained,lost,np.count_nonzero(delta),
                 format(np.percentile(delta,95),".6f"),format(max(delta),".6f"))
    print("Constrained flips", [sum(r["constrained_flips"] for r in rows) for rows in groups.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
