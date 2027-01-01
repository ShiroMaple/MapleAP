"""Local pixel workload comparison. No controller, capture, profile or game I/O.

The public benchmark never sets process-wide OpenCV options. Only a dedicated
offline process may vary caps between groups of completed pixel jobs.
No preset controls a detector threshold, a safety check, or a control clock.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import sys
from time import monotonic, perf_counter_ns, process_time_ns


@dataclass(frozen=True, slots=True)
class PerformancePreset:
    name: str
    vision_workers: int
    opencv_threads: int
    preview_interval: float
    preview_max_edge: int
    preview_quality: int
    incident_quality: int


_OPTIONS = {
    item.name: item for item in (
        PerformancePreset("balanced", 6, 8, .2, 900, 75, 82),
        PerformancePreset("low", 3, 2, .4, 640, 65, 72),
        PerformancePreset("performance", 8, 8, .25, 800, 72, 80),
    )
}
PRESETS = tuple(_OPTIONS)


def preset(name="balanced") -> PerformancePreset:
    """Missing or unrecognized saved options retain the original worker defaults."""
    return _OPTIONS.get(name, _OPTIONS["balanced"]) if type(name) is str else _OPTIONS["balanced"]


def configure_worker(name="balanced") -> PerformancePreset:
    """Limit OpenCV only in a dedicated worker. Never increase an existing cap."""
    import cv2

    selected = preset(name)
    if cv2.getNumThreads() > selected.opencv_threads:
        cv2.setNumThreads(selected.opencv_threads)
    return selected


_MAX_FRAMES = 4
_MAX_FILE = 12 * 1024**2
_MAX_PIXELS = 8 * 1024**2
_WORK_PIXELS = 1536 * 1024
_MAX_ENTRIES = 4096
_MAX_LINE = 16384
STAGES = ("match", "preview", "encode")
_SAMPLE = re.compile(
    r"(?:(?:tail_)?[0-9]{1,16}|[0-9]{6}_[0-9]{1,16}|frame_[0-9]{6,16}|"
    r"strike_[1-9][0-9]{0,15}_[1-9][0-9]{0,15}|incident|final)\.(?:jpe?g|png)", re.I)


def _local(source):
    value = os.fspath(source)
    if (not isinstance(value, str) or not value or value.replace("\\", "/").startswith("//")
            or "://" in value or "\0" in value):
        raise ValueError("Expected a local image or recording")
    path = Path(value)
    if os.name == "nt":
        from ctypes import windll

        root = path.absolute().anchor
        if (not re.fullmatch(r"[A-Za-z]:\\", root) or ":" in value[len(path.drive):]
                or any(Path(part).is_reserved() for part in path.parts[1:])
                or windll.kernel32.GetDriveTypeW(root) not in (2, 3, 5, 6)):
            raise ValueError("Expected a local volume")
    for part in (*reversed(path.parents), path):
        if part.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(part):
            raise ValueError("Choose a local recording without links")
    return path


def _files(directory):
    """Inspect known frame basenames only. Never follow paths inside a recording."""
    for folder in (directory, directory / "incidents"):
        if (folder.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(folder)
                or not folder.is_dir()):
            continue
        names = []
        with os.scandir(folder) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_ENTRIES:
                    break
                if _SAMPLE.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                    names.append(entry.name)
        names.sort(key=lambda s: (len(s), s.lower()))
        if names:
            # Spread a small fixed sample across the timeline. Bound decoding
            # retries even if a damaged directory contains many invalid images.
            seen = set()
            for count in (min(_MAX_FRAMES, len(names)), min(2 * _MAX_FRAMES, len(names))):
                for i in range(count):
                    index = round(i * (len(names) - 1) / max(1, count - 1))
                    if index not in seen:
                        seen.add(index)
                        yield folder / names[index]


def _fit(image):
    import cv2
    import numpy as np

    if (type(image) is not np.ndarray or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 32 or max(image.shape[:2]) > 16384
            or image.shape[0] * image.shape[1] > _MAX_PIXELS):
        raise ValueError("Expected a bounded BGR image")
    h, w = image.shape[:2]
    if h*w > _WORK_PIXELS:
        ratio = (_WORK_PIXELS / (h*w)) ** .5
        image = cv2.resize(image, (round(w*ratio), round(h*ratio)), interpolation=cv2.INTER_AREA)
    else:
        image = image.copy()
    image.flags.writeable = False
    return image


def _image(path):
    import cv2
    from PIL import Image

    from src.core.image_io import decode_image

    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_FILE:
        raise ValueError("Unavailable recording frame")
    with path.open("rb") as stream:
        data = stream.read(_MAX_FILE + 1)
    if not data or len(data) > _MAX_FILE:
        raise ValueError("Invalid image size")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as check:
            if check.width * check.height > _MAX_PIXELS or min(check.size) < 32 or max(check.size) > 16384:
                raise ValueError("Invalid image dimensions")
        return _fit(decode_image(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION))
    except (cv2.error, Image.DecompressionBombError, OSError, SyntaxError):
        raise ValueError("Invalid local recording image") from None


def _sources(source, cancel):
    import numpy as np

    if isinstance(source, np.ndarray):
        return "image", [_fit(source)]
    if source is not None:
        path = _local(source)
        if path.is_file():
            return "image", [_image(path)]
        if not path.is_dir():
            raise ValueError("Missing local recording")
        frames = []
        for item in _files(path):
            if cancel is not None and cancel.is_set():
                break
            try:
                frames.append(_image(item))
            except (OSError, ValueError, SyntaxError):
                continue
            if len(frames) == _MAX_FRAMES:
                break
        if frames:
            return "recording", frames
    # Deliberately independent of every game, profile and display size.
    # A deterministic one-megapixel texture works on an empty installation.
    rng = np.random.default_rng(701)
    texture = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    return "synthetic", [_fit(texture.repeat(2, axis=0).repeat(2, axis=1))]


def _templates(frame):
    """A common template workload, with no recognition or gameplay semantics."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    side = max(2, min(h, w) // 24)
    return tuple(np.ascontiguousarray(tile[:side, :side])
                 for band in np.array_split(gray, 2) for tile in np.array_split(band, 4, axis=1))


def _measure(pool, selected, frame, patches):
    """Time real FrameWork dispatch separately from optional JPEG work."""
    import cv2
    from src.core import frame_work
    from tools.patrol_worker import encode_preview

    start = perf_counter_ns()
    with frame_work.FrameWork(frame, {}, pool):
        gray = frame_work.grayscale(frame)
        probe = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        frame_work.prepare_templates(probe, patches)
        for patch in patches:
            _, score, _, _ = frame_work.resolve("match_ms", frame_work.template_peak, probe, patch)
            if not isfinite(score):
                raise RuntimeError("Invalid match result")
    matched = perf_counter_ns()
    preview = encode_preview(frame, max_edge=selected.preview_max_edge, quality=selected.preview_quality)
    shown = perf_counter_ns()
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, selected.incident_quality])
    encoded = perf_counter_ns()
    if not preview or not ok or not data.size:
        raise RuntimeError("JPEG encoder unavailable")
    return ((matched-start)/1e6, (shown-matched)/1e6, (encoded-shown)/1e6, len(preview), int(data.size))


def _summary(samples, cpu_ns, selected, opencv_threads=None):
    n = len(samples)
    stages = {}
    for index, stage in enumerate(STAGES):
        values = sorted(s[index] for s in samples)
        stages[stage] = {f"p{q}_ms": round(values[ceil(n*q/100)-1], 3) for q in (50, 95, 99)}

    def mean(index):
        return round(sum(s[index] for s in samples) / n, 3)

    # The original pXX_ms and means remain available to existing consumers.
    return dict(n=n, vision_workers=selected.vision_workers, opencv_threads=opencv_threads,
                stages=stages, **stages["match"], cpu_ms=round(cpu_ns / (n*1e6), 3),
                preview_ms=mean(1), encode_ms=mean(2), preview_bytes=round(mean(3)),
                encode_bytes=round(mean(4)))


def _choose(results):
    """Prefer the existing settings unless the measured trade-off is material."""
    base = results["balanced"]
    fast = results["performance"]
    low = results["low"]
    if (fast["p95_ms"] < .88 * base["p95_ms"] and fast["p50_ms"] <= 1.05 * base["p50_ms"]
            and fast["cpu_ms"] <= 1.25 * base["cpu_ms"] and fast["p95_ms"] < low["p95_ms"]):
        return "performance", "latency"
    if (low["p95_ms"] <= 1.12 * base["p95_ms"] and low["p50_ms"] <= 1.12 * base["p50_ms"]
            and low["cpu_ms"] < .88 * base["cpu_ms"]):
        return "low", "efficiency"
    return "balanced", "default"


def benchmark(source=None, *, cancel=None, progress=None, samples=24):
    """Run off the GUI thread. Only an explicit user choice should change a preset.

    source is a local run directory, a JPEG/PNG, a BGR array or None. An
    empty recording falls back to a synthetic texture. Each preset receives
    the same inputs, a warm-up and three interleaved groups with rotating order.
    CPU is process time per complete sample (pixel jobs, preview, one JPEG).
    Percentiles are separate for matching, preview generation, and encoding.
    The original top-level percentiles still refer to matching only. A short
    P99 can be the observed maximum. OpenCV keeps the caller's thread limit.
    This is neither capture timing nor a live decision/actuation benchmark.
    """
    return _benchmark(source, cancel, progress, samples, isolated=False)


def _benchmark(source, cancel, progress, samples, *, isolated):
    if type(samples) is not int or not 3 <= samples <= 120:
        raise ValueError("Choose 3 to 120 samples per preset")
    import cv2

    result = dict(cancelled=True, recommended=None, reason="cancelled", source=None,
                  samples=samples, source_frames=0, logical_cpus=os.cpu_count() or 1,
                  opencv_threads=cv2.getNumThreads(), isolated=isolated, results={})

    def stopped():
        return cancel is not None and cancel.is_set()

    if stopped():
        return result
    kind, frames = _sources(source, cancel)
    result.update(source=kind, source_frames=len(frames))
    if stopped():
        return result
    items = [(f, _templates(f)) for f in frames]
    results = {name: [] for name in PRESETS}
    cpu_ns = {name: 0 for name in PRESETS}
    total = len(PRESETS) * samples
    done = 0
    if progress is not None:
        progress(0, total)
    observed = {}

    def select(option):
        # All prefetched matches were resolved before the preceding call to
        # _measure returned. Never change a global cap with jobs in flight.
        limit = min(result["opencv_threads"], option.opencv_threads)
        if isolated and cv2.getNumThreads() != limit:
            cv2.setNumThreads(limit)
        actual = cv2.getNumThreads()
        if isolated and actual > limit:
            raise RuntimeError("Unavailable OpenCV thread limit")
        observed[option.name] = actual

    with ExitStack() as stack:
        pools = {}
        for name in PRESETS:
            if stopped():
                return result
            p = preset(name)
            pool = ThreadPoolExecutor(max_workers=p.vision_workers, thread_name_prefix="OfflinePixels")
            pools[name] = stack.enter_context(pool)
            if not isolated:
                _measure(pool, p, *items[0])
        for cycle in range(len(PRESETS)):
            for name in PRESETS[cycle:] + PRESETS[:cycle]:
                if stopped():
                    return result
                begin = cycle * samples // len(PRESETS)
                end = (cycle + 1) * samples // len(PRESETS)
                option = preset(name)
                select(option)
                if isolated:
                    # Identical unmeasured work for every group, whether or not
                    # the previous group happened to use the same OpenCV cap.
                    _measure(pools[name], option, *items[begin % len(items)])
                for index in range(begin, end):
                    if stopped():
                        return result
                    before = process_time_ns()
                    point = _measure(pools[name], option, *items[index % len(items)])
                    cpu_ns[name] += process_time_ns() - before
                    results[name].append(point)
                    done += 1
                    if progress is not None:
                        progress(done, total)
    if not stopped():
        summaries = {name: _summary(results[name], cpu_ns[name], preset(name), observed[name]) for name in PRESETS}
        chosen, reason = _choose(summaries)
        result.update(cancelled=False, results=summaries, recommended=chosen, reason=reason)
    return result


def _check_source(value):
    """Only null or an explicit portable, local sample. Never resolve journal fields."""
    if value is None:
        return None
    if (type(value) is not str or not Path(value).is_absolute() or ".." in Path(value).parts
            or any(ord(c) < 32 for c in value)):
        raise ValueError("Expected an absolute local path")
    path = _local(value)
    if not (path.is_dir() or (path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file())):
        raise ValueError("Choose a recording folder or a JPEG/PNG")
    return path


def offline_request(source=None, samples=24):
    """Single bounded UTF-8 line for the private child pipe. No shell arguments."""
    value = str(_local(source).absolute()) if source is not None else None
    _check_source(value)
    if type(samples) is not int or not 3 <= samples <= 120:
        raise ValueError("Invalid sample count")
    data = json.dumps(dict(source=value, samples=samples), ensure_ascii=False).encode("utf8") + b"\n"
    if len(data) > _MAX_LINE:
        raise ValueError("Local path too long")
    return data


def _serve(request, write):
    if not request.endswith(b"\n") or len(request) > _MAX_LINE:
        raise ValueError("Invalid request")
    obj = json.loads(request.decode("utf8"))
    if type(obj) is not dict or set(obj) != {"source", "samples"}:
        raise ValueError("Invalid request")
    source = _check_source(obj["source"])

    def send(**packet):
        write(json.dumps(packet, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n")

    result = _benchmark(source, None, lambda n, total: send(progress=[n, total]),
                        obj["samples"], isolated=True)
    send(report=result)


def offline_main(argv=()):
    """Dedicated offline entry point. No configuration writes, GUI or controller."""
    if argv:
        return 2
    session = None
    try:
        if sys.platform == "win32":
            # A windowed PyInstaller executable can have no sys.stdin/stdout.
            from threading import Event
            from tools.patrol_winpipe import acquire_windows_stdio

            session = acquire_windows_stdio(stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
            if session.error:
                return 1
            stop, end = Event(), monotonic()+10
            request = bytearray()
            while b"\n" not in request and len(request) <= _MAX_LINE and monotonic() < end:
                part = session.in_reader.poll_read(stop)
                if part == b"":
                    break
                if part:
                    request.extend(part)
            _serve(bytes(request), session.out_writer.write_all)
        else:
            if sys.stdin is None or sys.stdout is None or sys.stdin.isatty():
                return 1

            def write(data):
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()

            _serve(sys.stdin.buffer.readline(_MAX_LINE+1), write)
        return 0
    except (ValueError, TypeError, RecursionError):
        return 2
    except Exception:
        # Don't show a fatal GUI dialog or echo user paths to a diagnostic log.
        return 1
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    raise SystemExit(offline_main(sys.argv[1:]))
