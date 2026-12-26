"""H4/H5 display contracts independent of checkpoints and GPU."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from twin.src.utils.hud_status import draw_panel, guidance_status, offset_label


class StatusTests(unittest.TestCase):
    def target(self, source, mode="LANE_GUIDANCE", reason=None):
        return dict(mode=mode, offset_source=source, offset_cm=12.34 if not reason else None,
                    offset_px=-25.12, direction="LEFT", offset_unavailable_reason=reason)

    def test_estimated_sources(self):
        for source, tier, word in [("paired", "moderate", "two"), ("nominal", "low", "assumed"),
                                   ("recent_pair", "low", "recent")]:
            d = self.target(source)
            status = guidance_status(d)
            self.assertEqual(status["offset_status"], "estimated")
            self.assertEqual(status["guidance_confidence"], tier)
            self.assertIn(word, status["guidance_detail"].lower())
            self.assertEqual(offset_label(d), "Est. 12.3 cm  LEFT")

    def test_centroids_are_explicit_fallbacks(self):
        for head, mode in [("ego", "EGO_LANE_FALLBACK"), ("road", "UNMARKED_CORRIDOR_FALLBACK")]:
            d = self.target(head+"_centroid", mode, "region_centroid")
            status = guidance_status(d)
            self.assertEqual(status["guidance_source"], head.title()+" fallback")
            self.assertEqual(status["guidance_confidence"], "low")
            self.assertEqual(status["offset_status"], "pixel_only")
            self.assertEqual(offset_label(d), "Target 25.1 px  LEFT")

    def test_withheld_cm_retains_fit_and_explanation(self):
        for source, reason, detail in [
            ("paired", "unstable_pair", "inconsistent"),
            ("paired", "outside_measurement_region", "range"),
            ("recent_pair", "unmeasurable_prior_pair", "Prior"),
            ("nominal", "invalid_scale", "Invalid"),
            ("ego_edges", "region_edges", "ego region"),
            ("road_edges", "region_edges", "road region"),
        ]:
            d = self.target(source, reason=reason)
            status = guidance_status(d)
            self.assertIn(detail, status["guidance_detail"])
            self.assertEqual(status["guidance_confidence"], "low")
            self.assertEqual(status["guidance_source"], "Two boundaries" if source=="paired" else "One boundary")
            self.assertNotIn("cm", offset_label(d))

    def test_abstention_prioritizes_veto_over_fallback_reason(self):
        d = dict(mode="DRIVABLE_AREA_ONLY", fallback_rejections={"road": "width"},
                 guidance_rejection="pending_transition")
        status = guidance_status(d)
        self.assertEqual(status["guidance_confidence"], "none")
        self.assertEqual(status["offset_status"], "unavailable")
        self.assertIn("Waiting", status["guidance_detail"])
        self.assertEqual(offset_label(d), "Guidance unavailable")
        d.update(guidance_rejection=None)
        self.assertIn("width", guidance_status(d)["guidance_detail"])
        d.update(mode="NO_DETECTION", fallback_rejections={"road":"empty"})
        self.assertEqual(guidance_status(d)["guidance_source"], "No detection")

    def test_panel_bounds_and_lack_of_false_precision(self):
        for w, h in ((320, 568), (640, 360), (1280, 720), (1024, 240)):
            for d in (self.target("paired"), self.target("road_centroid","UNMARKED_CORRIDOR_FALLBACK",
                                                         "region_centroid"), dict(mode="NO_DETECTION")):
                frame = np.zeros((h, w, 3), np.uint8)
                with patch.object(cv2, "putText", wraps=cv2.putText) as calls:
                    draw_panel(frame, d, 120.0)
                labels = [c.args[1] for c in calls.call_args_list]
                self.assertIn("Uncalibrated", labels)
                self.assertIn("Model 120.0 FPS", labels)
                self.assertIn("Fit confidence " + guidance_status(d)["guidance_confidence"], labels)
                self.assertFalse(any("%" in t or "measured" in t.lower() for t in labels))
                for call in calls.call_args_list:
                    _, text, (x,y), font, size, _, thickness, _ = call.args
                    (width,height), baseline = cv2.getTextSize(text, font, size, thickness)
                    self.assertGreaterEqual(min(x, y-height), 0)
                    self.assertLess(x+width, w)
                    self.assertLess(y+baseline, h/2)
