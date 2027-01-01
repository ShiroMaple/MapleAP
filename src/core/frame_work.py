"""One decision's read-only pixel work and diagnostic timings.

Only the decision thread sees the scope. Workers return numbers/arrays, never
update detectors, advance scan intervals, authorize input or publish results.
"""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from time import perf_counter

import cv2


_current = ContextVar("frame_work", default=None)


def limit_worker_threads():
    """Call once in a dedicated process, before any vision worker starts.

    The per-frame pool, scanner and OCR already run concurrently. Avoid
    fanning individual OpenCV operations out to every logical CPU as well.
    Respect a smaller existing limit, including a single-thread build.
    """
    if cv2.getNumThreads() > 8:
        cv2.setNumThreads(8)


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


def note(key, value):
    work = _current.get()
    if work is not None:
        work.timing[key] = value


def prepare_next(fn, *args):
    """Submit a single immutable reference calculation to the existing pool.

    Unlike a same-frame prefetch this future belongs to the reference owner.
    Its result is useful only while that exact reference remains installed.
    """
    work = _current.get()
    if work is None or work.pool is None:
        return None
    try:
        return work.pool.submit(fn, *args)
    except RuntimeError:
        return None


def request_supply(kind, captured):
    """Revoke optional movement early. Only a final, validated row can press a key."""
    work = _current.get()
    if work is not None and kind in ("potion_hp", "potion_mp"):
        work.supply_requested_at = perf_counter()
        if work.yield_to_supply is not None:
            timed("supply_yield_ms", work.yield_to_supply, kind, captured)


def timed(key, fn, *args, **kwargs):
    if _current.get() is None:
        return fn(*args, **kwargs)
    start = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        note(key, elapsed(start))


def grayscale(frame):
    work = _current.get()
    if work is None or work.frame is not frame:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if work.gray is None:
        work.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return work.gray


def cached_vitals(owner, frame, measure):
    """Share a single bar reading between health and supply for this exact capture."""
    work = _current.get()
    if work is None or frame is not work.frame:
        return measure(owner, frame)
    if work.vitals is None or work.vitals[0] is not owner:
        work.vitals = owner, measure(owner, frame)
    return work.vitals[1]


def padded_crop(frame, l, t, r, b, left, right):
    """Share the exact same crop only while this decision's geometry is unchanged."""
    work = _current.get()
    remember = work is not None and work.pool is not None and work.frame is frame
    bounds = (l, t, r, b, left, right)
    if remember and work.crop is not None and work.crop[0] == bounds:
        return work.crop[1]
    image = frame[t:b, l:r]
    if left or right:
        image = cv2.copyMakeBorder(image, 0, 0, left, right, cv2.BORDER_CONSTANT)
    if remember:
        work.crop = bounds, image
    return image


def _compute(fn, args, options):
    start = perf_counter()
    result = fn(*args, **options)
    return result, elapsed(start)


class FrameWork:
    def __init__(self, frame, timing, pool: ThreadPoolExecutor | None):
        self.frame = frame
        self.gray = None
        self.vitals = None
        self.crop = None
        self.timing = timing
        self.pool = pool
        self.jobs = {}
        self.yield_to_supply = None
        self.supply_requested_at = None

    def __enter__(self):
        self.token = _current.set(self)
        return self

    def __exit__(self, *_):
        _current.reset(self.token)
        self.vitals = None
        for _, future in self.jobs.values():
            future.cancel()

    def prepare(self, pipeline):
        if self.pool is None:
            return
        camera = getattr(getattr(pipeline, "scene", None), "camera", None)
        for component in (getattr(pipeline, "warning", None), camera, pipeline):
            prepare = getattr(type(component), "prepare_pixels", None)
            if prepare is not None:
                prepare(component, self.frame)


def _job_key(fn, arrays, options):
    return fn, tuple(map(id, arrays)), tuple(sorted(options.items()))


def prefetch(fn, *arrays, **options):
    work = _current.get()
    if work is None or work.pool is None:
        return False
    key = _job_key(fn, arrays, options)
    if key not in work.jobs:
        # Pin the arrays until consumption even if the camera resets.
        work.jobs[key] = arrays, work.pool.submit(_compute, fn, arrays, options)
    return True


def resolve(key, fn, *arrays, **options):
    """Reuse work only for these exact arrays within this one decision."""
    work = _current.get()
    if work is None:
        return fn(*arrays, **options)
    job = work.jobs.pop(_job_key(fn, arrays, options), None)
    result, duration = job[1].result() if job is not None else _compute(fn, arrays, options)
    work.timing[key] = max(work.timing.get(key, 0), duration)
    return result


def template_peak(gray, template):
    return cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))


def prepare_templates(gray, templates):
    for template in templates:
        if all(s >= t for s, t in zip(gray.shape, template.shape)):
            prefetch(template_peak, gray, template)
