"""Offline artifact tests. The reference-weight test runs when A is present."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from twin.src import package_model as pkg


class PackageTests(unittest.TestCase):
    def test_reject_before_load(self):
        lock = json.loads(pkg.LOCK.read_text())
        with patch.object(torch, "load") as load:
            with self.assertRaisesRegex(ValueError, "Original checkpoint"):
                pkg.encode(b"wrong model", lock["model"])
            with self.assertRaisesRegex(ValueError, "Bundle"):
                pkg.verify(b"truncated", lock)
            load.assert_not_called()

    def test_exact_members_and_manifest(self):
        weights = b"placeholder"
        data = pkg.archive(weights, {"arch": "v2lf"})
        self.assertEqual(data, pkg.archive(weights, {"arch": "v2lf"}))
        lock = dict(bundle_sha256=pkg.digest(data), weights_sha256=pkg.digest(weights), model={})
        with self.assertRaisesRegex(ValueError, "manifest"):
            pkg.verify(data, lock)
        with self.assertRaisesRegex(ValueError, "Inference weights"):
            pkg.verify(data, dict(lock, weights_sha256="0"*64))
        buf = io.BytesIO(data)
        with pkg.zipfile.ZipFile(buf, "a") as z:
            z.writestr("../extra", b"x")
        with self.assertRaisesRegex(ValueError, "contents"):
            pkg.verify(buf.getvalue(), dict(lock, bundle_sha256=pkg.digest(buf.getvalue())))

    def test_no_clobber(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights.pth"
            pkg.publish(path, b"existing")
            pkg.publish(path, b"existing")
            with self.assertRaises(ValueError):
                pkg.publish(path, b"other")
            self.assertEqual(path.read_bytes(), b"existing")


@unittest.skipUnless(pkg.REFERENCE.is_file(), "local Experiment A required")
class ReferencePackage(unittest.TestCase):
    def test_rebuild_and_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tool = "twin/src/package_model.py"

            def run(cwd, script, *args):
                return subprocess.run([sys.executable, "-B", "-I", script, *args], cwd=cwd,
                                      check=True, capture_output=True, text=True)

            bundle = root/"A.zip"
            run(pkg.PROJECT, tool, "build", "--bundle", str(bundle))
            lock = json.loads(pkg.LOCK.read_text())
            self.assertEqual(pkg.digest(bundle.read_bytes()), lock["bundle_sha256"])
            shutil.copytree(pkg.PROJECT/"twin/src", root/"twin/src",
                            ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(pkg.LOCK, root/"twin")
            run(root, tool, "unpack", "--bundle", str(bundle))
            path = root/pkg.WEIGHTS
            state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
            original = torch.load(pkg.REFERENCE, map_location="cpu", weights_only=True)["model_state_dict"]
            self.assertEqual(state.keys(), original.keys())
            for key in state:
                self.assertTrue(torch.equal(state[key], original[key]), key)
            # No training folders, docs, datasets or original checkpoint in the receiving tree.
            import cv2
            import numpy as np
            self.assertTrue(cv2.imwrite(str(root/"sample.png"), np.zeros((360, 640, 3), np.uint8)))
            run(root, "twin/src/infer.py", "--weights", str(path), "--source", "sample.png",
                "--output", "demo", "--cpu-threads", "1")
            self.assertTrue((root/"demo/hud_sample.png").is_file())

