"""Independent LF5 checks on small, known geometries. No checkpoint required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from twin.src import diagnose_lanes as lf5
from src.utils.lane_diagnostics import measure, path_rows, path_summary, scores
from src.utils.metrics import BinarySegMetric


def label():
    # Straight 20 px JSON path at y = 0.5 in validation coordinates.
    obj = dict(category="lane/single white", id=3, poly2d=[[0, 1, "L"], [40, 1, "L"]],
               attributes=dict(style="solid", direction="parallel"))
    return dict(attributes=dict(scene="highway", timeofday="night", weather="rainy"),
                frames=[dict(objects=[obj, dict(category="car")])])


class DiagnosticsTests(unittest.TestCase):
    def test_strict_sweep_matches_existing_metric_including_ties_and_void(self):
        prob = np.array([[.5, .55, .7, 1, .9, .3, .1]], np.float32)
        target = np.array([[1, 1, 0, 255, 1, 0, 0]])
        counts, _, sweep = measure(prob, target)
        self.assertEqual((counts["pixels"], counts["tp"], counts["fp"], counts["fn"]), (6, 2, 1, 1))
        for t, cm in sweep.items():
            metric = BinarySegMetric()
            metric.update(torch.from_numpy(prob) > t, torch.from_numpy(target))
            self.assertEqual([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], metric.cm.tolist())
            for name in ("iou", "precision", "recall"):
                self.assertEqual(scores(cm)[name], getattr(metric, name)())
        self.assertEqual(scores(counts)["f1"], 2/3)

    def test_disk_not_square_and_asymmetric_matching(self):
        target = np.zeros((7, 7), np.uint8)
        target[0, 0] = 1
        prob = np.zeros_like(target, dtype=float)
        prob[1, 1] = prob[3, 4] = 1
        counts, shape, _ = measure(prob, target)
        result = scores(counts)
        self.assertEqual(result["f1_1px"], 0)
        self.assertEqual(result["precision_2px"], .5)
        self.assertEqual(result["recall_2px"], 1)
        self.assertEqual(result["f1_4px"], 2/3)
        self.assertEqual(result["f1_5px"], 1)
        self.assertEqual(shape["pred_components"], 2)

    def test_empty_and_missed_images(self):
        empty = np.zeros((3, 5))
        for prob, target, key in [(empty, empty, "empty_predictions"),
                                  (empty+1, empty, "false_positive_images"),
                                  (empty, empty+1, "missed_images")]:
            counts, _, _ = measure(prob, target)
            self.assertEqual(counts[key], 1)
            self.assertEqual(scores(counts)["f1_5px"], 0)
            self.assertEqual(counts["negative_fp_pixels"], int(prob.sum()))

    def test_pooled_counts_and_separate_versions(self):
        line = np.ones((1, 20))
        empty = line * 0
        summary, tables = lf5.collect([("a", line, line, empty, label()),
                                       ("b", line, empty, empty, label())])
        old, new = (summary[v] for v in lf5.VERSIONS)
        self.assertEqual(old["iou"], .5)
        self.assertEqual(old["f1"], 2/3)
        self.assertEqual(new["false_positive_images"], 2)
        self.assertEqual(new["precision_5px"], 0)
        self.assertEqual(new["by_condition"]["timeofday"]["night"]["images"], 2)
        self.assertEqual(len(tables["frames.csv"]), 4)
        self.assertEqual(len(tables["paths.csv"]), 2)
        self.assertEqual(summary["paths"]["category"]["single white"]["coverage_2px"], 1)

    def test_path_internal_gap_and_end_miss(self):
        pred = np.zeros((1, 20), bool)
        pred[0, [0, 10]] = True
        row, = path_rows("frame", label(), pred)
        self.assertAlmostEqual(row["length_px"], 20)
        self.assertEqual(row["internal_gaps_5px"], 1)
        self.assertAlmostEqual(row["longest_miss_px"], 7)
        self.assertAlmostEqual(row["coverage_2px"], 8/20)
        missing, = path_rows("frame", label(), pred & False)
        self.assertEqual(missing["internal_gaps_5px"], 0)
        self.assertEqual(path_summary([row, missing])["unsupported_2px"], 1)
        self.assertAlmostEqual(path_summary([row, missing])["coverage_2px"], .2)

    def test_reject_invalid_masks_and_predictions(self):
        x = np.ones((2, 2))
        for prob, target in [(x, x*255), (x, x*2), (x, x.T[:1]), (x*np.nan, x), (x*2, x)]:
            with self.assertRaises(ValueError):
                measure(prob, target)

    def test_prediction_contract(self):
        class Echo(torch.nn.Module):
            def forward(self, x):
                self.state = self.training, torch.is_grad_enabled(), torch.is_autocast_enabled("cpu")
                return -x, x, x

        model = Echo()
        batch = (torch.zeros(2, 1, 2, 2), None, torch.ones(2, 2, 2), torch.ones(2))
        device = torch.device("cpu")
        with torch.amp.autocast("cpu"):
            result = list(lf5.predictions(model, [batch], device))
        self.assertEqual(model.state, (False, False, False))
        self.assertEqual(len(result), 2)
        self.assertTrue((result[0][0] == .5).all())
        with self.assertRaises(ValueError):
            list(lf5.predictions(model, [(*batch[:3], torch.tensor([1., .25]))], device))
        batch[0].fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            list(lf5.predictions(model, [batch], device))

    def test_publish_repeat_and_preserve_different_report(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "report"
            for _ in range(2):
                lf5.publish(dest, {}, {"frames.csv": [dict(tp=1)]})
            file = dest / "frames.csv"
            original = file.read_bytes()
            with self.assertRaises(FileExistsError):
                lf5.publish(dest, {}, {"frames.csv": [dict(tp=2)]})
            self.assertEqual(file.read_bytes(), original)
