"""LF3 diagnostic controls using known geometry and deliberate mask defects."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from twin.src.utils.audit_lane_masks import (
    check_previous, digest, envelope, image_support, normals, review_candidates, sample_path, write_csv,
)


class LaneAudit(unittest.TestCase):
    def setUp(self):
        self.path = sample_path([[0, 200, "L"], [1280, 200, "L"]])
        self.mask = np.zeros((360, 640), np.uint8)
        self.mask[99:101] = 1

    def test_two_pixel_reference_and_clipping(self):
        check = envelope(self.path, self.mask)
        self.assertEqual(check["missing"] + check["extra"] + check["uncovered"], 0)
        self.assertEqual(check["outside"], 1)
        self.assertEqual(normals(self.path, self.mask)["width_mean"], 2)

    def test_detect_gap_shift_and_thickening(self):
        gap = self.mask.copy()
        gap[:, 240:260] = 0
        self.assertGreater(envelope(self.path, gap)["uncovered"], 0)
        self.assertGreater(normals(self.path, gap)["zero_width"], 0)
        shifted = envelope(self.path, np.roll(self.mask, 2, axis=0))
        self.assertGreater(shifted["extra"], 0)
        self.assertGreater(shifted["missing"], 0)
        self.mask[98:102] = 1
        self.assertGreater(envelope(self.path, self.mask)["extra"], 0)
        self.assertEqual(normals(self.path, self.mask)["width_mean"], 4)

    def test_cubic_direction_and_sampling(self):
        path = sample_path([[20, 100, "L"], [100, 100, "C"], [100, 300, "C"],
                            [300, 300, "C"], [300, 100, "L"]])
        self.assertLessEqual(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 0.100001)
        self.assertLess(np.linalg.norm(path - [100, 125], axis=1).min(), 0.051)

    def test_gradient_controls_find_known_offset(self):
        image = np.zeros((360, 640, 3), np.uint8)
        image[102:] = 255
        support = image_support(image, self.mask)
        self.assertGreater(support["grad_0_2"], support["grad_0_0"])
        self.assertEqual(support["grad_0_10"], 0)

    def test_review_separates_empty_and_weak_annotations(self):
        row = dict(name="x", split="val", pixels=10, near_legacy=4, support_pixels=10,
                   grad_0_0=1, **{k: 2 for k in ("grad_-10_0", "grad_10_0", "grad_0_-10", "grad_0_10")})
        frames = [dict(row, pixels=0), row, dict(row, near_legacy=5, grad_0_0=3)]
        self.assertEqual([r["reasons"] for r in review_candidates(frames)],
                         ["empty", "low_legacy_agreement|weak_image_edges"])

    def test_repeat_tolerates_only_gradient_roundoff(self):
        with TemporaryDirectory() as tmp:
            old = Path(tmp)
            new = old / "new"
            new.mkdir()
            row = dict(name="example", pixels=10, support_pixels=10, grad_0_0=30)
            write_csv(old / "frames.csv", [row])
            (old / "paths.csv").write_bytes(b"example")
            summary = {k: digest((old / k).read_bytes()) for k in ("frames.csv", "paths.csv")}
            (old / "summary.json").write_text(json.dumps(summary))
            write_csv(new / "frames.csv", [dict(row, grad_0_0=30.000001)])
            check_previous(old, new, summary)
            for change in (dict(pixels=11), dict(grad_0_0=30.001)):
                write_csv(new / "frames.csv", [dict(row, **change)])
                with self.assertRaises(ValueError):
                    check_previous(old, new, summary)
            (old / "paths.csv").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "Changed"):
                check_previous(old, new, summary)

