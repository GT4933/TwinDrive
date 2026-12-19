"""Shared controls for optional IDD lane supervision."""
import hashlib
import math
from pathlib import Path
import re

if __package__:
    from .split_data import YOLOP
else:
    from split_data import YOLOP

REVIEW_FILE = Path(__file__).with_name("yolop_exclude_train.txt")
DEFAULT_YOLOP_WEIGHT = 0.25
SELF_TRAINING = "masks_lanes_pseudo"


def yolop_exclusions():
    names = REVIEW_FILE.read_text(encoding="utf-8-sig").splitlines()
    pattern = re.compile(r"idd_lite_[0-9]+_(?:frame)?[0-9]+\.png")
    if not names or len(set(names)) != len(names) or any(not pattern.fullmatch(n) for n in names):
        raise ValueError(f"Invalid or duplicate IDD lane exclusion in {REVIEW_FILE}")
    return frozenset(names)


def review_digest():
    return hashlib.sha256("\n".join(sorted(yolop_exclusions())).encode()).hexdigest()


def resolve_pseudo_weight(value, directory):
    if value is None:
        return DEFAULT_YOLOP_WEIGHT if directory == YOLOP else 0.5
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Pseudo weight must be finite and nonnegative")
    return value


def add_pseudo_arguments(parser, *, pipeline=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--yolop", action="store_true", help="Enable reviewed YOLOP lane masks (weight 0.25)")
    group.add_argument("--no-pseudo-lanes", dest="pseudo_lanes", action="store_false",
                       help="Disable IDD lane supervision (default)")
    group.add_argument("--pseudo-lanes", action="store_true",
                       help="Enable the selected IDD teacher folder")
    parser.set_defaults(pseudo_lanes=False)
    parser.add_argument("--pseudo-weight", type=float, help="Relative lane loss weight (zero disables)")
    parser.add_argument("--pseudo-dir", default=YOLOP if pipeline else None, choices=[YOLOP] if pipeline else None,
                        help="Teacher folder under train/ (direct --pseudo-lanes defaults to self-training)")


def resolve_pseudo_arguments(parser, args):
    if args.yolop and args.pseudo_dir not in (None, YOLOP):
        parser.error("--yolop conflicts with the selected --pseudo-dir")
    if args.yolop:
        args.pseudo_lanes = True
        args.pseudo_dir = YOLOP
    del args.yolop
    if args.pseudo_dir is None:
        args.pseudo_dir = SELF_TRAINING
    if Path(args.pseudo_dir).name != args.pseudo_dir or args.pseudo_dir in ("", ".", ".."):
        parser.error("--pseudo-dir must name a folder under train/")
    if args.pseudo_dir.casefold() == YOLOP.casefold():
        args.pseudo_dir = YOLOP
    try:
        weight = resolve_pseudo_weight(args.pseudo_weight, args.pseudo_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.pseudo_lanes and args.pseudo_weight is not None and weight:
        parser.error("Enable --yolop or --pseudo-lanes before setting a positive --pseudo-weight")
    args.pseudo_weight = weight
    args.pseudo_lanes = args.pseudo_lanes and weight > 0
    args.yolop_review = review_digest() if args.pseudo_lanes and args.pseudo_dir == YOLOP else None


def pseudo_suffix(args):
    if not args.pseudo_lanes:
        return ""
    teacher = "yolop" if args.pseudo_dir == YOLOP else "pseudo"
    return f"_{teacher}_{args.pseudo_weight}"
