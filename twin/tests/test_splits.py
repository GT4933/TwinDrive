"""Small raw-data fixtures for both BDD layouts and IDD sequence identity."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from twin.src.utils.check_processed import verify
from twin.src.utils.prepare_data import build
from twin.src.utils.split_data import YOLOP, Sample, catalog, check_membership, read, reviewed_exclusions


def put(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    shape = (12, 16, 3) if path.suffix == ".jpg" else (12, 16)
    if not cv2.imwrite(str(path), np.full(shape, value, np.uint8)):
        raise OSError(path)


class SplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = Path(directory.name)
        self.raw = self.project / "data/raw"
        self.root = self.project / "data/processed/g3"
        self.pool = self.raw / "bdd100k_images_10k/10k/train"
        self.idd = self.raw / "idd20k_lite"
        for split, stem, value in (("train", "a-1", 25), ("val", "b-2", 55)):
            put(self.pool / f"{stem}.jpg", value)
            self.bdd_labels(self.raw, split, stem)
        self.frame("train", "10", 80)
        self.frame("train", "11", 100)
        self.frame("val", "20", 120)

    def frame(self, split, seq, value):
        put(self.idd / "leftImg8bit" / split / seq / "same_image.jpg", value)
        put(self.idd / "gtFine" / split / seq / "same_label.png", 0)
        put(self.idd / "gtFine" / split / seq / "same_inst_label.png", 2)

    def bdd_labels(self, base, split, stem):
        for folder in ("bdd_seg_gt", "bdd_lane_gt"):
            put(base / folder / split / f"{stem}.png", 255)
        put(self.raw / "bdd100k_drivable_maps/labels" / split / f"{stem}_drivable_id.png", 1)

    def check(self, **kwargs):
        return verify(self.root, samples=catalog(self.project), **kwargs)

    def semantic_labels(self):
        for split, stem, value in (("train", "c-3", 140), ("train", "b-7", 150),
                                   ("train", "d-4", 140), ("val", "c-8", 160),
                                   ("val", "a-3", 170), ("val", "e-9", 180)):
            put(self.pool.parent / split / f"{stem}.jpg", value)
        labels = self.raw / "bdd100k_seg_maps/labels"
        for image in self.pool.parent.glob("*/*.jpg"):
            put(labels / image.parent.name / f"{image.stem}_train_id.png", 0)
        mask = labels / "train/c-3_train_id.png"
        ids = read(mask)
        ids[:, 4:8], ids[:, 8:] = 18, 255
        self.assertTrue(cv2.imwrite(str(mask), ids))
        return mask

    def test_semantic_assignments_protect_both_validation_sets(self):
        self.semantic_labels()
        audit = {}
        samples = catalog(self.project, audit)
        self.assertEqual(audit, {"a-1": "existing_train", "b-2": "existing_val",
                                 "c-3": "train", "d-4": "duplicate_of_c-3",
                                 "a-3": "group_conflict", "c-8": "group_conflict",
                                 "b-7": "group_conflict", "e-9": "val_semantic"})
        report = build(self.root, self.project)
        self.assertEqual(report["train"]["bdd_semantic_only"], 1)
        self.assertEqual(report["val"]["total"], 2)
        self.assertEqual(report["val_semantic"]["total"], 1)
        self.assertEqual(report["shared_groups"], 0)
        mask = read(self.root / "train/masks_drivable/bdd_semantic_c-3.png")
        self.assertEqual(mask[0, ::160].tolist(), [255, 0, 128, 128])
        for key, error in (("c-3", "Duplicate sample"), ("a-9", "Sequence in both")):
            leak = Sample("val_semantic", f"bdd_semantic_{key}.png", Path(f"{key}.jpg"), Path("mask"))
            with self.assertRaisesRegex(ValueError, error):
                check_membership([*samples, leak])
        (self.root / "val_semantic" / YOLOP).mkdir()
        with self.assertRaisesRegex(ValueError, "validation"):
            self.check()

    def test_bad_semantic_annotations(self):
        mask = self.semantic_labels()
        put(mask, 19)
        with self.assertRaisesRegex(ValueError, "Invalid semantic"):
            build(self.root, self.project)
        put(mask, 255)
        with self.assertRaisesRegex(ValueError, "All semantic pixels ignored"):
            build(self.root, self.project)
        self.assertTrue(cv2.imwrite(str(mask), np.zeros((16, 12), np.uint8)))
        audit = {}
        catalog(self.project, audit)
        self.assertEqual(audit["c-3"], "dimension_mismatch")
        mask.rename(mask.with_suffix(".missing"))
        with self.assertRaisesRegex(ValueError, "Incomplete semantic"):
            catalog(self.project)

    def test_review_excludes_exact_training_frame_after_reserving_group_and_pixels(self):
        self.assertEqual(len(reviewed_exclusions()), 30)
        key = "00e9be89-00001005"
        for split, stem, value in (("train", key, 205), ("train", "z-copy", 205),
                                   ("val", "00e9be89-99999999", 215)):
            put(self.pool.parent / split / f"{stem}.jpg", value)
        self.semantic_labels()
        report = build(self.root, self.project)
        self.assertEqual(report["semantic_review_excluded"], 1)
        audit = json.loads((self.root / "semantic_audit.json").read_text())
        self.assertEqual(audit[key], "review_excluded")
        self.assertEqual(audit["z-copy"], "duplicate_of_" + key)
        self.assertEqual(audit["00e9be89-99999999"], "group_conflict")
        self.assertTrue((self.pool / f"{key}.jpg").is_file())
        self.assertTrue((self.raw / f"bdd100k_seg_maps/labels/train/{key}_train_id.png").is_file())
        self.assertFalse(list(self.root.rglob(f"bdd_semantic_{key}.png")))
        self.check(against_raw=True)
        (self.root / "train/images" / f"bdd_semantic_{key}.png").touch()
        with self.assertRaisesRegex(ValueError, "extra"):
            self.check()

    def test_review_keeps_other_frames_in_group_and_protects_both_validation_sets(self):
        for split, stem, value in (("train", "00e9be89-00001005", 210),
                                   ("train", "00e9be89-00001010", 211),
                                   ("val", "051c0564-3f2fbff4", 212),
                                   ("train", "0ae24ffb-691516ec", 213)):
            put(self.pool.parent / split / f"{stem}.jpg", value)
        self.bdd_labels(self.raw, "val", "0ae24ffb-691516ec")
        self.semantic_labels()
        audit = {}
        samples = catalog(self.project, audit)
        self.assertEqual(audit["00e9be89-00001005"], "review_excluded")
        self.assertEqual(audit["00e9be89-00001010"], "train")
        self.assertEqual(audit["051c0564-3f2fbff4"], "val_semantic")
        self.assertEqual(audit["0ae24ffb-691516ec"], "existing_val")
        build(self.root, self.project)
        audit["00e9be89-00001005"] = "train"
        with self.assertRaisesRegex(ValueError, "Semantic assignments"):
            verify(self.root, samples=samples, audit=audit)

    def test_review_rejects_duplicates_and_invalid_names(self):
        config = self.project / "exclusions.txt"
        with patch("twin.src.utils.split_data.REVIEW_FILE", config):
            for content in ("", "../bdd_semantic_00e9be89-00001005.png", "idd_lite_10_same.png",
                            "bdd_semantic_00e9be89-00001005.png\n" * 2):
                config.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "semantic exclusion"):
                    reviewed_exclusions()

    def test_label_membership_and_sequence_ids(self):
        put(self.pool.parent / "test/a-1.jpg", 9)
        report = build(self.root, self.project)
        self.assertEqual(report["unique_images"], 5)
        self.assertEqual(report["train"]["idd"], 2)
        self.assertEqual(report["val"]["bdd"], 1)
        self.assertTrue((self.root / "val/images/bdd100k_b-2.png").exists())
        self.assertTrue((read(self.root / "train/masks_drivable/idd_lite_10_same.png") == 255).all())
        self.check(against_raw=True)

    def test_full_layout(self):
        base = self.project / "datasets"
        for split, stem in (("train", "c-1"), ("val", "d-1")):
            put(base / "100k" / split / f"{stem}.jpg", 55)
            self.bdd_labels(base, split, stem)
        self.assertEqual({s.name for s in catalog(self.project) if s.domain == "bdd"},
                         {"bdd100k_c-1.png", "bdd100k_d-1.png"})

    def test_shared_sequence_rejected(self):
        put(self.idd / "leftImg8bit/val/10/other_image.jpg", 17)
        put(self.idd / "gtFine/val/10/other_label.png", 0)
        with self.assertRaisesRegex(ValueError, "Sequence in both"):
            catalog(self.project)

    def test_missing_label_does_not_use_other_split(self):
        path = self.raw / "bdd_lane_gt/val/b-2.png"
        path.rename(self.raw / "bdd_lane_gt/train/b-2.png")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            catalog(self.project)

    def test_duplicate_pixels_block_publish_and_keep_existing_data(self):
        build(self.root, self.project)
        put(self.pool / "b-2.jpg", 25)
        with self.assertRaisesRegex(ValueError, "Duplicate image pixels"):
            build(self.root, self.project)
        self.check()
        with self.assertRaisesRegex(ValueError, "disagree with raw"):
            self.check(against_raw=True)

    def test_stale_files_rejected_then_removed_by_rebuild(self):
        build(self.root, self.project)
        stale = self.root / "val/images/extra.png"
        put(stale, 0)
        with self.assertRaisesRegex(ValueError, "extra"):
            self.check()
        build(self.root, self.project)
        self.assertFalse(stale.exists())
        put(self.root / "val/masks_ego/bdd100k_b-2.png", 255)
        with self.assertRaisesRegex(ValueError, "Invalid shape"):
            self.check()

    def test_mask_substitution_rejected_even_with_matching_dimensions(self):
        build(self.root, self.project)
        target = self.root / "val/masks_drivable/bdd100k_b-2.png"
        target.write_bytes((self.root / "val/masks_lanes/idd_lite_20_same.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Changed image or mask"):
            self.check()

    def test_incomplete_pseudo_training_set_rejected(self):
        build(self.root, self.project)
        (self.root / "train" / YOLOP).mkdir()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check(pseudo=YOLOP)

    def test_idd_void_migration_preserves_yolop_bytes(self):
        path = self.idd / "gtFine/train/10/same_label.png"
        ids = read(path)
        ids[:, 4:] = 6
        self.assertTrue(cv2.imwrite(str(path), ids))
        build(self.root, self.project)
        train = self.root / "train"
        (train / YOLOP).mkdir()
        name = "idd_lite_10_same.png"
        original = {}
        for seq, value in (("10", 255), ("11", 128)):
            label = train / YOLOP / f"idd_lite_{seq}_same.png"
            self.assertTrue(cv2.imwrite(str(label), np.full((360, 640), value, np.uint8),
                                        [cv2.IMWRITE_PNG_COMPRESSION, 9]))
            original[label.name] = label.read_bytes()

        # The previous binary encoding stored both background and void as 0.
        ids[:, 8:] = 255
        self.assertTrue(cv2.imwrite(str(path), ids))
        with self.assertRaisesRegex(ValueError, "IDD void pixels"):
            self.check()
        report = build(self.root, self.project, reuse=train)
        self.assertEqual(report["train"]["idd_void_pixels"], 360 * 320)
        self.assertEqual(report["train"]["idd_frames_with_void"], 1)
        self.assertEqual(report["pseudo_train"], {"supervised": 1, "ignored": 1})
        self.assertEqual(read(train / "masks_drivable" / name)[0, ::160].tolist(), [255, 0, 128, 128])
        self.assertEqual(original, {f.name: f.read_bytes() for f in (train / YOLOP).iterdir()})

        # Changing a valid class must block publication even for an identical image.
        ids[:, :4] = 1
        self.assertTrue(cv2.imwrite(str(path), ids))
        with self.assertRaisesRegex(ValueError, "Cannot preserve YOLOP"):
            build(self.root, self.project, reuse=train)
        self.assertEqual(original[name], (train / YOLOP / name).read_bytes())

    def test_idd_rejects_invalid_or_empty_class_maps(self):
        raw = self.idd / "gtFine/val/20/same_label.png"
        for value, message in ((7, "Invalid idd"), (255, "All idd pixels ignored")):
            put(raw, value)
            with self.assertRaisesRegex(ValueError, message):
                build(self.root, self.project)

    def test_legacy_pseudo_import_requires_matching_pixels(self):
        build(self.root, self.project)
        train = self.root / "train"
        old = self.root.parent / "train"
        for folder in ("images", "masks_drivable"):
            (old / folder).mkdir(parents=True)
            (old / folder / "idd_lite_same.png").write_bytes(
                (train / folder / "idd_lite_10_same.png").read_bytes())
        (old / YOLOP).mkdir()
        cv2.imwrite(str(old / YOLOP / "idd_lite_same.png"), np.full((360, 640), 255, np.uint8))
        summary = build(self.root, self.project, reuse=old)
        self.assertEqual(summary["pseudo_train"], {"supervised": 1, "ignored": 1})
        self.assertTrue((read(train / YOLOP / "idd_lite_11_same.png") == 128).all())
        (self.root / "val" / YOLOP).mkdir()
        with self.assertRaisesRegex(ValueError, "validation"):
            self.check()
