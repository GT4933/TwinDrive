"""Inference-only options shared by the HUD and pipeline entry points."""
import argparse
import math


DEFAULT_THRESHOLD = 0.50
RESIZE_MODES = ("letterbox", "stretch")
DEFAULT_RESIZE = RESIZE_MODES[0]
DEFAULT_SMOOTHING = 0.4


def positive_samples(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Sample count must be positive")
    return count


def validate_smoothing(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("Smoothing must be finite and in [0, 1]")
    return value


def validate_threshold(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite probability threshold in [0, 1]")
    return value


def _parse_threshold(value):
    try:
        return validate_threshold(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def add_inference_arguments(parser):
    parser.add_argument("--camera-geometry", help="JSON camera assumptions for the unpadded view")
    parser.add_argument("--smooth", type=validate_smoothing, default=DEFAULT_SMOOTHING,
                        help="Video EMA weight of the newest frame in [0, 1] (default %(default)s, 0 disables)")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default=DEFAULT_RESIZE,
                        help="Preserve input aspect ratio with padding (default) or stretch to 640x360")
    for head in ("road", "lane", "ego"):
        parser.add_argument(f"--{head}-thresh", type=_parse_threshold, default=DEFAULT_THRESHOLD,
                            help=f"Inference only, {head} pixels require probability > threshold "
                                 "(0 to 1, default %(default)s)")
    ego = parser.add_mutually_exclusive_group()
    ego.add_argument("--use-ego", dest="use_ego", action="store_true",
                     help="Enable road-constrained ego HUD and fallback (default for v2lf)")
    ego.add_argument("--no-ego", dest="use_ego", action="store_false",
                     help="Disable the ego HUD and fallback, keeping raw predictions available")
    parser.set_defaults(use_ego=None)
