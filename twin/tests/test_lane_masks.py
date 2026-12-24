"""LF2 geometry, provenance, failure isolation and LF4 supervision tests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from twin.src.utils import dataset
from twin.src.utils.dataset import TwinDriveTrainingDataset, TwinLiteNetDataset, validation_transform
from twin.src.utils.prepare_data import build as build_g3
from twin.src.utils.prepare_lane_masks import LABELS, OUTPUT, ROOT, build, verify
from twin.src.utils.lane_raster import render_label, segments


def lane(points, number=1, kind="single white"):
    return {"category": "lane/" + kind, "poly2d": points, "id": number,
            "attributes": {"style": "solid", "direction": "parallel"}}


def label(*objects, name="frame"):
    return {"name": name, "frames": [{"timestamp": 10000, "objects": list(objects)}]}


class LaneGeometry(unittest.TestCase):
    def test_two_pixel_strokes_and_boundary_clipping(self):
        for y in (200, 201, 201.3):
            obj = lane([[0, y, "L"], [1280.8, y, "L"]])
            mask, _ = render_label(label(obj), "frame")
            self.assertEqual(mask.shape, (360, 640))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(np.all((mask == 255).sum(axis=0) == 2))
        obj = lane([[101, 0, "L"], [101, 720.4, "L"]])
        mask, _ = render_label(label(obj), "frame")
        self.assertTrue(np.all((mask == 255).sum(axis=1) == 2))

    def test_open_paths_without_bridges(self):
        first = lane([[100, 100, "L"], [100, 200, "L"], [200, 200, "L"]])
        second = lane([[300, 200, "L"], [500, 200, "L"]], 2, "crosswalk")
        mask, counts = render_label(label(first, second, {"category": "car"}), "frame")
        self.assertEqual(counts, {"single white": 1, "crosswalk": 1})
        self.assertEqual(mask[75, 75], 0)
        self.assertEqual(mask[100, 125], 0)
        self.assertEqual(cv2.connectedComponents(mask)[0] - 1, 2)
        self.assertFalse(render_label(label({"category": "bus"}), "frame")[0].any())

    def test_outgoing_cubic_controls_and_mixed_paths(self):
        points = [[20, 100, "L"], [100, 100, "C"], [100, 300, "C"],
                  [300, 300, "C"], [300, 100, "L"], [400, 100, "L"]]
        mask, _ = render_label(label(lane(points)), "frame")
        self.assertEqual(mask[125, 100], 255)  # B(0.5) in output coordinates
        self.assertEqual(mask[150, 100], 0)    # control polygon is not the curve
        self.assertEqual(mask[50, 100], 0)     # nor is its chord
        self.assertEqual(mask[50, 30], 255)
        self.assertEqual(mask[50, 180], 255)
        points[4][2] = "C"
        points[5][2] = "C"
        points.extend([[500, 100, "C"], [600, 100, "L"]])
        self.assertEqual(list(segments(points))[-1][1].tolist(), [300, 50])

    def test_reject_invalid_labels(self):
        valid = lane([[0, 0, "L"], [100, 100, "L"]])
        for invalid in [label(name="other"), label(valid, valid), label(lane([])),
                        label(lane([[0, 0, "C"], [100, 100, "L"]])),
                        label(lane([[float("nan"), 0, "L"], [100, 100, "L"]])),
                        label(lane([[0, 0, "L"], [1400, 500, "L"]]))]:
            with self.assertRaises(ValueError):
                render_label(invalid, "frame")


class LaneFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.parent = self.project / ROOT
        self.dest = self.project / OUTPUT
        raw = self.project / "data/raw"

        def put(path, pixel, rgb=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            shape = (720, 1280, 3) if rgb else (720, 1280)
            self.assertTrue(cv2.imwrite(str(path), np.full(shape, pixel, np.uint8)))

        for i, split in enumerate(("train", "val")):
            key = f"{i}-a"
            put(raw / "bdd100k_images_10k/10k/train" / f"{key}.jpg", 40 + i, True)
            for folder in ("bdd_lane_gt", "bdd_seg_gt"):
                put(raw / folder / split / f"{key}.png", 255)
            put(raw / "bdd100k_drivable_maps/labels" / split / f"{key}_drivable_id.png", 1)
            put(raw / f"idd20k_lite/leftImg8bit/{split}/{i}/x_image.jpg", 80 + i, True)
            put(raw / f"idd20k_lite/gtFine/{split}/{i}/x_label.png", 0)
            path = self.project / LABELS / split / f"{key}.json"
            path.parent.mkdir(parents=True)
            obj = lane([[10, 20, "L"], [900, 20, "L"]])
            path.write_text(json.dumps(label(obj, name=key)))
        build_g3(self.parent, self.project)


class LaneOverlay(LaneFixture):
    def test_replay_and_opt_in(self):
        def original():
            return {p: hashlib.sha256(p.read_bytes()).digest() for p in self.parent.rglob("*") if p.is_file()}

        before = original()
        summary = build(self.project)
        self.assertEqual(summary, verify(self.project))
        self.assertEqual(before, original())
        with self.assertRaises(FileExistsError):
            build(self.project)
        for split in ("train", "val"):
            base = self.parent / split
            ds = TwinLiteNetDataset(base, transform=validation_transform(), bdd_lane_root=self.dest)
            old = TwinLiteNetDataset(base, transform=validation_transform())
            self.assertEqual(old.filenames, ds.filenames)
            self.assertTrue(old[0][2].all())
            self.assertEqual(ds[0][2].sum().item(), 894)  # 445 columns plus round caps
            self.assertTrue((ds[1][2] == old[1][2]).all())
        path = self.dest / "val/masks_lanes/bdd100k_1-a.png"
        self.assertTrue(cv2.imwrite(str(path), np.zeros((360, 640), np.uint8)))
        with self.assertRaisesRegex(ValueError, "altered"):
            ds[0]
        with self.assertRaisesRegex(ValueError, "differs"):
            verify(self.project)

    def test_lf4_ignores_only_the_selected_training_lane_target(self):
        build(self.project)
        train, val = self.parent / "train", self.parent / "val"
        name = "bdd100k_0-a.png"
        path = self.dest / "train/masks_lanes" / name
        before = path.read_bytes()
        options = dict(with_ego=True, transform=validation_transform())
        # Include a validation ID in the fixture to test split isolation.
        names = frozenset({name, "bdd100k_1-a.png"})
        with patch.object(dataset, "LF4_LANE_EXCLUSIONS", names):
            legacy = TwinDriveTrainingDataset(train, **options)
            reviewed = TwinDriveTrainingDataset(train, bdd_lane_root=self.dest, **options)
            inspection = TwinLiteNetDataset(train, is_train=False, bdd_lane_root=self.dest, **options)
            validation = TwinLiteNetDataset(val, is_train=False, bdd_lane_root=self.dest, **options)
            self.assertEqual(reviewed.filenames, legacy.filenames)
            self.assertEqual(reviewed.bdd_lane_exclusions, {name})
            self.assertFalse(TwinLiteNetDataset(val, bdd_lane_root=self.dest).bdd_lane_exclusions)
            sample, road_weight = reviewed[0]
            original, _ = legacy[0]
            self.assertEqual(road_weight.item(), 1.)
            for k in (0, 1, 4):
                self.assertTrue(sample[k].equal(original[k]))
            self.assertTrue((sample[2] == reviewed.LANE_IGNORE).all())
            self.assertEqual(sample[3].item(), 0.)
            self.assertEqual(original[3].item(), 1.)
            for ds in (inspection, validation):
                self.assertEqual(ds[0][2].sum().item(), 894)
                self.assertEqual(ds[0][3].item(), 1.)
            self.assertEqual(path.read_bytes(), before)
            # Exclusion must never bypass integrity checks.
            self.assertTrue(cv2.imwrite(str(path), np.zeros((360, 640), np.uint8)))
            with self.assertRaisesRegex(ValueError, "altered"):
                reviewed[0]

    def test_no_cross_split_fallback_or_partial_output(self):
        path = self.project / LABELS / "train/0-a.json"
        path.rename(self.project / LABELS / "val/0-a.json")
        with self.assertRaises(FileNotFoundError):
            build(self.project)
        self.assertFalse(self.dest.exists())

    def test_reject_changed_source_even_if_pixels_match(self):
        build(self.project)
        path = self.project / LABELS / "train/0-a.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Manifest disagrees"):
            verify(self.project)

    def test_reject_wrong_split_in_overlay(self):
        build(self.project)
        path = self.dest / "manifest.json"
        data = json.loads(path.read_bytes())
        data["masks"][0]["split"] = "val"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "split membership"):
            TwinLiteNetDataset(self.parent / "train", bdd_lane_root=self.dest)

    def test_reject_wrong_id_and_stale_parent(self):
        path = self.project / LABELS / "val/1-a.json"
        previous = path.read_bytes()
        path.write_text(json.dumps(label(name="0-a")))
        with self.assertRaisesRegex(ValueError, "matching frame"):
            build(self.project)
        self.assertFalse(self.dest.exists())
        path.write_bytes(previous)
        build(self.project)
        manifest = self.parent / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            TwinLiteNetDataset(self.parent / "val", bdd_lane_root=self.dest)

