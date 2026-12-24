"""Shared options for selecting the BDD lane annotation set."""
from pathlib import Path

from .lane_raster import POLICY
from .split_data import ROOT

LEGACY = ROOT.name
LF2 = POLICY["version"]
VERSIONS = (LEGACY, LF2)


def add_lane_version(parser, *, evaluation=False):
    choices = VERSIONS + (("both",) if evaluation else ())
    parser.add_argument("--lane-version", choices=choices, default=LEGACY,
                        help="BDD lane masks. g3 preserves A–D. g3_lane_v1 uses the verified LF2 overlay.")
    if evaluation:
        parser.add_argument("--eval-json", type=Path, help="Save a versioned evaluation report to a new JSON file")


def lane_root(parent, version):
    if version not in VERSIONS:
        raise ValueError(f"Unknown lane version {version!r}")
    return None if version == LEGACY else Path(parent).with_name(LF2)
