"""Render and check H4/H5 on both local checkpoints. Pass a fresh output folder."""
import csv
from collections import Counter
from pathlib import Path
import sys

import cv2
import torch

from twin.tests.hc6_validation import HC6, MODELS, ROOT, VAL, MANIFEST_SHA, ObservedPipeline, digest


def run(folder):
    check = HC6()
    check.assertTrue(torch.cuda.is_available())
    check.assertEqual(digest(VAL.parent / "manifest.json"), MANIFEST_SHA)
    torch.set_num_threads(1)
    with (ROOT / "hc345/frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    folder.mkdir(exist_ok=False, parents=True)
    with (folder / "hud.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        fields = ("mode", "guidance_source", "guidance_confidence", "offset_status",
                  "guidance_detail", "offset_cm", "offset_px", "direction", "calibration_status")
        writer.writerow(["model", "image", *fields])
        for model, (weights, sha) in MODELS.items():
            check.assertEqual(digest(weights), sha)
            pipe = ObservedPipeline(weights_path=weights)
            records = [r for r in rows if r["model"] == model and r["lane"] == "50"]
            check.assertEqual(len(records), 658)
            check.assertEqual({r["name"] for r in records}, {p.name for p in (VAL / "images").glob("*.png")})
            counts, seen = Counter(), set()
            for row in records:
                frame = cv2.imread(str(VAL / "images" / row["name"]))
                hud, data, _ = pipe.process_image(frame)
                check.assertEqual(hud.shape, frame.shape)
                check.compare(data, row, "on_", False, counts)
                expected = "estimated" if row["on_offset"] else "pixel_only" if row["on_x"] else "unavailable"
                tier = "none" if not row["on_x"] else (
                    "moderate" if row["on_source"] == "paired" and row["on_offset"] else "low")
                check.assertEqual(data["offset_status"], expected)
                check.assertEqual(data["guidance_confidence"], tier)
                check.assertEqual("fallback" in data["guidance_source"], "FALLBACK" in row["on_mode"])
                check.assertTrue(data["guidance_detail"])
                writer.writerow([model, row["name"], *(data[k] for k in fields)])
                key = data["offset_source"] or data["mode"].lower()
                if data["guidance_rejection"]:
                    key = data["guidance_rejection"]
                elif data["offset_unavailable_reason"] == "unstable_pair":
                    key = "unstable_pair"
                if key not in seen:
                    check.assertTrue(cv2.imwrite(str(folder / f"{model}_{key}.png"), hud))
                    seen.add(key)
            print(model, counts, sorted(seen), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
