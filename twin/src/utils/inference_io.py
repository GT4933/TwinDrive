"""Input selection and checked publication of inference outputs."""
from contextlib import contextmanager
import math
from pathlib import Path
import random
import tempfile

import cv2


def select_images(source, output, count, random_sample, bdd_only):
    if count < 1:
        raise ValueError("Sample count must be positive")
    if not source.exists():
        raise FileNotFoundError(f"Missing image source '{source}'")
    if source.is_dir():
        if source.resolve() == output.resolve():
            raise ValueError("Choose a separate output folder for batch inference")
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    else:
        paths = [source]
    if bdd_only:
        paths = [p for p in paths if not p.name.lower().startswith("idd_lite")]
    if not paths:
        raise ValueError(f"No matching images in '{source}'")
    return random.sample(paths, min(count, len(paths))) if random_sample else paths[:count]


def check_destination(source, target):
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError(f"Output would overwrite input '{source}'")
    if target.exists() and not target.is_file():
        raise IsADirectoryError(f"Expected an output file at '{target}'")


@contextmanager
def staged_output(target):
    """Only replace an existing output once its replacement has been checked."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".hud-") as folder:
        staged = Path(folder) / target.name
        yield staged
        staged.replace(target)


def save_image(target, image):
    with staged_output(target) as staged:
        if not cv2.imwrite(str(staged), image) or not staged.is_file() or not staged.stat().st_size:
            raise OSError(f"Could not write image '{target}'")


def video_rate(cap, path):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video frame rate {fps} for '{path}'")
    return fps


def verify_video(path, size, fps, count):
    """OpenCV write() has no success flag. Decode after finalization before reporting success."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not math.isclose(video_rate(cap, path), fps, rel_tol=1e-4, abs_tol=0.001):
            raise OSError(f"Could not verify encoded video or frame rate for '{path}'")
        for index in range(count):
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape[:2][::-1] != size:
                raise OSError(f"Missing or invalid encoded frame {index + 1} in '{path}'")
        if cap.read()[0]:
            raise OSError(f"Unexpected extra frames in '{path}'")
    finally:
        cap.release()
