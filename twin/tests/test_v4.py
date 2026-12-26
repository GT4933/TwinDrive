"""Synthetic checks for V4 frame identity, polygon validation and thumbnail matching."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from twin.src.utils.v4_compare import nearest, polygons
from twin.src.utils.v4_idd import export_keys, overlaps


class Correspondence(unittest.TestCase):
    def test_frame_stem_alone_is_not_identity(self):
        a = dict(sequence="10",frame="frame0011",split="train",name="10_frame0011",
                 file_hash="abc",pixels="a",processed="1")
        b = dict(a,sequence="20",split="val",name="20_frame0011",file_hash="def",pixels="b",
                 processed="2",path="img",semantic="gt")
        self.assertEqual(overlaps([a],[b]),dict(name=0,sequence=0,frame=1,file_hash=0,pixels=0,processed=0))
        with TemporaryDirectory() as temp:
            path = Path(temp)/"keys.csv"
            export_keys([a,b],path)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["frame_stem_also_in_train"],"1")
            self.assertEqual(rows[0]["sequence"],"20")

    def test_duplicate_pixels_survive_rename(self):
        a = dict(name="train",sequence="a",frame="one",file_hash="raw",pixels="native",processed="scaled")
        b = dict(a,name="val",sequence="b",frame="two",file_hash="another")
        self.assertEqual(overlaps([a],[b])["pixels"],1)

    def test_class_and_coordinates(self):
        self.assertEqual(len(polygons(b"11 0 0 0 1 1 1")),1)
        for bad in (b"10 0 0 0 1 1 1",b"11 0 0 0 1 nan 1",b"11 0 0 0 1 1 1.2",b"11 0 0 0 1"):
            with self.assertRaises(ValueError):
                polygons(bad)

    def test_photometric_match(self):
        a = np.array([[0,1],[2,3]])
        rows = nearest([2*a+30],[np.flip(a),a,np.zeros_like(a)],["wrong","right","blank"])
        self.assertEqual(rows[0]["name"],"right")
        self.assertAlmostEqual(rows[0]["correlation"],1,places=6)

