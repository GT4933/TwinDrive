"""Shared semantic road supervision options for TwinDrive training."""
import math

DEFAULT_SEMANTIC_WEIGHT = 0.25


def validate_semantic_weight(value):
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Semantic weight must be finite and nonnegative")
    return weight


def add_semantic_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--semantic-weight", type=validate_semantic_weight, default=DEFAULT_SEMANTIC_WEIGHT,
                       help="TwinDrive semantic-only road loss weight (default: %(default)s, 0 excludes these frames)")
    group.add_argument("--no-semantic", dest="semantic_weight", action="store_const", const=0.0,
                       help="TwinDrive baseline without semantic-only training frames")
