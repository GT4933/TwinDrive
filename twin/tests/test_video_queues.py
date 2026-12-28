"""Bounded worker lifetime, ordering, error propagation and real MP4 checks."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import run_pipeline
from twin.src import benchmark, infer


class Queues(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.clip = self.root/"test.mp4"
        self.clip.touch()
        self.out = self.root/"output.mp4"
        self.trace = self.root/"trace.jsonl"
        self.out.write_bytes(b"original")
        self.frames = [np.full((48,80,3), i*16, np.uint8) for i in range(12)]
        self.model = MagicMock()
        self.model.process_image.side_effect = self.process

    def process(self, frame):
        data = dict(geometry=SimpleNamespace(content_size=(80,48)), mode="LANE_GUIDANCE",
                    direction="CENTER", offset_normalized=0., diagnostics={"marker":int(frame[0,0,0])})
        return frame.copy(), data, 25.

    def run_video(self, decode, encode):
        with patch.object(infer, "ADASInferencePipeline", return_value=self.model), contextlib.redirect_stdout(io.StringIO()):
            infer.run_video_inference(self.clip, self.out, decision_trace=self.trace,
                                      decode_depth=decode, encode_depth=encode)

    def test_cli(self):
        for option in ("--decode-depth", "--encode-depth"):
            for parse in (infer.main, run_pipeline.parse_args, benchmark.parse_args):
                for args in ([option,"1"], ["--video","v",option,"-1"], ["--video","v",option,"5"]):
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                        parse(args)

    def test_real_fractional_rate_and_trace(self):
        writer = cv2.VideoWriter(str(self.clip), cv2.VideoWriter_fourcc(*"mp4v"),29.97,(80,48))
        self.assertTrue(writer.isOpened())
        try:
            for frame in self.frames:
                writer.write(frame)
        finally:
            writer.release()
        for decode, encode in ((0,0),(0,1),(1,0),(1,1),(4,4)):
            self.trace = self.root/f"{decode}_{encode}.jsonl"
            self.run_video(decode,encode)
            records = [json.loads(s) for s in self.trace.read_text().splitlines()]
            self.assertEqual([r["frame"] for r in records], list(range(12)))
            self.assertEqual([r["marker"] for r in records], sorted({r["marker"] for r in records}))
            cap = cv2.VideoCapture(str(self.out))
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 29.97, places=2)
                pixels = [cap.read()[1] for _ in records]
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()
            if decode == encode == 0:
                serial = records, pixels
            self.assertEqual(records, serial[0])
            np.testing.assert_array_equal(pixels, serial[1])

    def codecs(self):
        cap, writer = MagicMock(), MagicMock()
        cap.get.side_effect = lambda k: 25 if k == cv2.CAP_PROP_FPS else len(self.frames)
        cap.read.side_effect = [(True,f) for f in self.frames]+[(False,None)]
        return cap, writer

    def test_depth_one_overlaps_and_blocks_in_order(self):
        cap, writer = self.codecs()
        started, second = threading.Event(), threading.Event()
        main = threading.get_ident()
        seen = []

        def write(frame):
            self.assertNotEqual(threading.get_ident(), main)
            if not seen:
                started.set()
                self.assertTrue(second.wait(5))
                self.assertEqual(self.model.process_image.call_count, 2)
            seen.append(int(frame[0,0,0]))

        def process(frame):
            self.assertEqual(threading.get_ident(), main)
            if frame[0,0,0] == 16:
                self.assertTrue(started.wait(5))
                second.set()
            return self.process(frame)

        self.model.process_image.side_effect = process
        writer.write.side_effect = write
        with patch.object(cv2,"VideoCapture",return_value=cap), patch.object(cv2,"VideoWriter",return_value=writer):
            infer.process_stream(self.clip, lambda:self.model, self.out, decode_depth=1, encode_depth=1)
        self.assertEqual(seen, list(range(0,192,16)))
        cap.release.assert_called_once()
        writer.release.assert_called_once()

    def test_worker_errors_do_not_publish(self):
        for issue in ("read","last_write","release","truncated","model","open"):
            cap, writer = self.codecs()
            self.model.process_image.side_effect = self.process
            if issue=="read":
                cap.read.side_effect = [(True,self.frames[0]), OSError("decoder")]
            elif issue=="last_write":
                writer.write.side_effect = [None]*11+[OSError("encoder")]
            elif issue=="release":
                writer.release.side_effect = OSError("release")
            elif issue=="truncated":
                cap.read.side_effect = [(True,self.frames[0]), (False,None)]
            elif issue=="model":
                self.model.process_image.side_effect = RuntimeError("model")
            else:
                writer.isOpened.return_value = False
            with self.subTest(issue=issue), patch.object(cv2,"VideoCapture",return_value=cap), \
                    patch.object(cv2,"VideoWriter",return_value=writer), self.assertRaises((OSError,RuntimeError)):
                self.run_video(2,2)
            self.assertEqual(self.out.read_bytes(), b"original")
            self.assertFalse(self.trace.exists())
            self.assertFalse(list(self.root.glob(".hud-*")))
            cap.release.assert_called_once()
            writer.release.assert_called_once()
            self.assertFalse(any(t.name.startswith("video-") for t in threading.enumerate()))
