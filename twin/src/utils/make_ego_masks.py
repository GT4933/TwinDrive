"""Compatibility entry point. Rebuild all splits and masks together."""
if __package__:
    from .prepare_data import rebuild
else:
    from prepare_data import rebuild


if __name__ == "__main__":
    rebuild()
