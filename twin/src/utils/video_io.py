"""Bounded offline video I/O. Each codec is opened, used and closed on one thread."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import perf_counter

import cv2

from .inference_io import video_rate


def depth(value):
    if isinstance(value, str):
        value = int(value)
    if type(value) is not int or not 0 <= value <= 4:
        raise ValueError("Video queue depth must be an integer from 0 through 4")
    return value


def add_video_options(parser):
    for name in ("decode", "encode"):
        parser.add_argument(f"--{name}-depth", type=depth, default=0, metavar="0..4",
                            help=f"Outstanding {name} jobs including active work (0 runs inline)")


def _call(worker, fn, *args):
    return worker.submit(fn, *args).result() if worker else fn(*args)


class VideoIO:
    """Backpressure on both sides. Only the caller touches the model and profiler."""
    def __init__(self, stack: ExitStack, source, decode_depth, encode_depth, profile):
        self.stack, self.profile = stack, profile
        self.decode_depth, self.encode_depth = depth(decode_depth), depth(encode_depth)
        self.reads, self.writes = deque(), deque()
        self.reader = self.worker("decode") if self.decode_depth else None
        self.encoder = None
        self.writer = None
        self.eof = False
        self.cap = _call(self.reader, cv2.VideoCapture, str(source))
        stack.callback(_call, self.reader, self.cap.release)
        self.fps, self.expected = _call(self.reader, self.metadata, source)

    def worker(self, name):
        return self.stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"video-{name}"))

    def metadata(self, source):
        if not self.cap.isOpened():
            raise OSError(f"Could not open video '{source}'")
        return video_rate(self.cap, source), self.cap.get(cv2.CAP_PROP_FRAME_COUNT)

    def _read(self):
        start = perf_counter()
        ok, frame = (False, None) if self.eof else self.cap.read()
        self.eof = not ok
        return start, perf_counter(), ok, frame

    def read(self):
        if not self.reader:
            return self._read()
        while len(self.reads) < self.decode_depth:
            self.reads.append(self.reader.submit(self._read))
        result = self.reads.popleft().result()
        if result[2]:
            self.reads.append(self.reader.submit(self._read))
        return result

    def open_writer(self, path, size):
        self.encoder = self.worker("encode") if self.encode_depth else None
        self.writer = _call(self.encoder, cv2.VideoWriter, str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                            self.fps, size)
        self.stack.callback(_call, self.encoder, self._release)
        if not _call(self.encoder, self.writer.isOpened):
            raise OSError(f"Could not open video writer for '{path}'")

    def _release(self):
        start = perf_counter()
        self.writer.release()
        if self.profile:
            self.profile.finalize_ms = 1000 * (perf_counter() - start)

    def _write(self, frame):
        start = perf_counter()
        self.writer.write(frame)
        return start, perf_counter()

    def _retire(self):
        index, read_start, submitted, future = self.writes.popleft()
        start, end = future.result()
        if self.profile:
            # The corresponding finish() ran before the next write or drain.
            self.profile.rows[index].update(write=(end-start)*1000, encode_queue=(start-submitted)*1000,
                                            frame_total=(end-read_start)*1000)

    def write(self, frame, index, read_start):
        if not self.encoder:
            start, end = self._write(frame)
            if self.profile:
                self.profile.row["write"] = (end-start)*1000
            return
        before = perf_counter()
        if len(self.writes) == self.encode_depth:
            self._retire()
        submitted = perf_counter()
        if self.profile:
            self.profile.row["encode_backpressure"] = (submitted-before)*1000
        # HUDVisualizer returns independent frame storage. Never reuse it until written.
        self.writes.append((index, read_start, submitted, self.encoder.submit(self._write, frame)))

    def drain(self):
        while self.writes:
            self._retire()
