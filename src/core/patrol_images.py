"""Client-independent recording of frames already captured by a session."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from shutil import disk_usage

import cv2


def encode_jpeg(image, jpeg444_quality=None):
    """Optional per-profile chroma preservation. Older OpenCV retains its native encoding."""
    if jpeg444_quality is not None and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
        if type(jpeg444_quality) is not int or not 1 <= jpeg444_quality <= 100:
            raise ValueError("Invalid JPEG quality")
        return cv2.imencode(".jpg", image, [
            cv2.IMWRITE_JPEG_QUALITY, jpeg444_quality,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return cv2.imencode(".jpg", image)


class TrialImages:
    def __init__(self, output, final_only):
        self.output = output
        self.final_only = final_only
        self.latest = None
        self.jpeg444_quality = None

    def capture(self, index, image):
        if self.final_only and image is not None:
            self.latest = (index, image)

    def record(self, index, image):
        if not self.final_only:
            self.write(f"{index}.jpg", image)

    def write(self, name, image):
        ok, jpeg = encode_jpeg(image, self.jpeg444_quality)
        if not ok:
            raise OSError(f"Evidence write failed: {name}")
        jpeg.tofile(self.output / name)
        return True

    def finish(self):
        if self.latest is not None:
            index, image = self.latest
            self.write("final.jpg", image)
            return index


class TailImages(TrialImages):
    """Keep raw references only until shutdown. No encoding on the capture thread."""
    def __init__(self, output, final_only, cfg):
        super().__init__(output, final_only)
        self.tail = deque(maxlen=cfg["tail_frames"])
        self.seconds = cfg["tail_sec"]
        self.jpeg444_quality = cfg.get("jpeg444_quality")
        self.strikes = deque()
        self._samples = OrderedDict()

    def record(self, index, image):
        super().record(index, image)
        if self.strikes:
            self.save_strikes()

    def finish(self):
        if self.strikes:
            self.save_strikes(flush=True)
        return super().finish()

    def save_strikes(self, flush=False):
        # The existing image writer runs off the decision and capture threads.
        frames = self.tail.copy()
        while self.strikes and frames:
            row, press = self.strikes[0]
            delays = (0.15, 0.30, 0.45, 0.60)
            if not flush and frames[-1][1] < press + delays[-1]:
                return
            self.strikes.popleft()
            selected = [f for f in frames if f[0] == row["frame"]]
            before = next((f for f in reversed(frames) if f[1] <= press), None)
            if before and (not selected or before[0] > selected[-1][0]):
                selected.append(before)
            for delay in delays:
                after = next((f for f in frames if f[1] >= press + delay), None)
                if after and (not selected or selected[-1][0] != after[0]):
                    selected.append(after)
            row["samples"] = []
            for index, at, image in selected:
                name = f"strike_{row['frame']}_{index}.jpg"
                accepted = self.write(name, image)
                if accepted is False:
                    continue
                # The manual writer returns None and builds its own index once
                # queued images have reached disk. Do not duplicate its cache.
                if accepted:
                    self._samples[index] = dict(file=name, frame=index, time=at)
                    if len(self._samples) > 8191:
                        self._samples.popitem(last=False)
                row["samples"].append(dict(file=name, frame=index, offset_ms=round((at-press)*1000)))

    def sample_index(self, final_frame, tail=()):
        """After drain, keep native sample clocks, excluding frames already indexed."""
        indexed = {item["frame"] for item in tail}
        indexed.add(final_frame)
        slots = 8192 - len(indexed)
        return [self._samples[i] for i in sorted(self._samples.keys() - indexed)[-slots:]] if slots > 0 else []

    def capture(self, index, image, at):
        super().capture(index, image)
        if image is not None:
            self.tail.append((index, at, image))
            while self.tail and at-self.tail[0][1] > self.seconds:
                self.tail.popleft()

    def dump(self, reason):
        if reason in ("deadline", "hotkey", "manual", "finished"):
            return []
        saved = []
        for index, at, image in list(self.tail):
            if not self.final_only and (self.output/f"{index}.jpg").is_file():
                name = f"{index}.jpg"
            else:
                name = f"tail_{index}.jpg"
                self.write(name, image)
            saved.append(dict(frame=index, time=at, file=name))
        return saved


class FullFrameWriter(TrialImages):
    """Bound full-frame recording independently of the input and decision loop."""

    def __init__(self, output, quality, *, capacity=8):
        super().__init__(output, False)
        self.jpeg444_quality = quality
        self._capacity = capacity
        self._pending = deque()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="PatrolFrames")
        self.captured = self.saved = self.dropped = 0
        self.failed = False

    def _write_frame(self, name, image):
        if self.failed:
            return
        try:
            if self.saved % 8 == 0 and disk_usage(self.output).free < image.nbytes * 16:
                raise OSError("Low disk space")
            self.write(name, image)
            self.saved += 1
        except (OSError, cv2.error, ValueError):
            self.failed = True

    def offer(self, name, image):
        self.captured += 1
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if self.failed or len(self._pending) >= self._capacity:
            self.dropped += 1
            return False
        # The next grab may reuse the same capture buffer.
        self._pending.append(self._pool.submit(self._write_frame, name, image.copy()))
        return True

    def finish(self):
        self._pool.shutdown()
        while self._pending:
            self._pending.popleft().result()
        return dict(captured=self.captured, saved=self.saved, dropped=self.dropped,
                    failed=self.failed, write_failures=self.captured-self.saved-self.dropped)


class BackgroundSamples(TailImages):
    """Bound outstanding JPEGs when a client handles decisions on the capture thread."""

    def __init__(self, output, final_only, cfg):
        super().__init__(output, final_only, cfg)
        self._pool = None
        self._pending = deque()
        self.dropped = 0

    def write(self, name, image):
        if not name.startswith("strike_"):
            return super().write(name, image)
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if len(self._pending) >= 8:
            self.dropped += 1
            return False
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="PatrolSamples")
        self._pending.append(self._pool.submit(super().write, name, image))
        return True

    def drain(self):
        """Only wait for storage after the actuator has released all keys."""
        try:
            self.save_strikes(flush=True)
        finally:
            if self._pool:
                self._pool.shutdown()
                self._pool = None
        while self._pending:
            self._pending.popleft().result()
