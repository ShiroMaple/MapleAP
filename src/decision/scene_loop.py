"""Bounded capture -> inference -> actuator. No replay of a backlog."""
from collections import deque
from math import ceil
from queue import Empty, Full, Queue
from statistics import median
from threading import Thread
from time import monotonic, perf_counter

from src.core.frame_work import FrameWork, elapsed, timed
from src.core.load_budget import LoadBudget
from src.telemetry.metrics import dose_receipt
from src.telemetry.intent import remember_intent


def _supply_timings(row):
    receipt = dose_receipt(row)
    if receipt is not row:
        row["press_time"] = receipt["press_time"]
    timing = row.get("timing")
    if not timing or row.get("supply") not in ("potion_hp", "potion_mp"):
        return
    timing["supply_dispatch_age_ms"] = round((row["execute_at"] - row["time"]) * 1000, 3)
    if receipt.get("sent") == row["supply"] and row.get("press_time") is not None:
        timing["supply_press_age_ms"] = round((row["press_time"] - row["time"]) * 1000, 3)


class Latest(Queue):
    def __init__(self):
        super().__init__(1)
        self.replaced = None

    def publish(self, value, *, report_replaced=False):
        # Single producer. A concurrent reader may already have taken the item.
        try:
            self.put_nowait(value)
        except Full:
            try:
                old = self.get_nowait()
                if report_replaced:
                    if isinstance(old, dict):
                        old["receipt_replaced"] = True
                    self.replaced = old
            except Empty:
                pass
            self.put_nowait(value)


class IntentQueue(Latest):
    publish_start = None

    def publish(self, value):
        # Last point on the producer side. A consumer may run immediately
        # after the queue accepts the row, including before e.publish returns.
        if self.publish_start is not None and isinstance(value, dict) and "timing" in value:
            value["timing"]["publish_ms"] = elapsed(self.publish_start)
            self.publish_start = None
        super().publish(value, report_replaced=True)


class SceneLoop:
    def __init__(self, executor, pipeline, health, save, *, appearance=None, discovery=None, observer=None):
        self.discovery = discovery
        self.executor, self.pipeline = executor, pipeline
        self.appearance = appearance
        self.health, self.save = health, save
        self.observer = observer
        self.take_settings = getattr(observer, "take_settings", None)
        self.frames, self.intents = Latest(), IntentQueue()
        self.telemetry = None
        self.review = None
        self.clips = None
        self.accounting = None
        self.images = Queue(8)
        self.rows = []
        self.incidents = {}
        self.captured = self.unsaved = 0
        self.errors = []
        self.last_capture = self.last_decision = None
        self.quiescent = False
        self.stop_timing = {}
        self.vision_pool = None
        self.load_budget = LoadBudget()
        self.recent_timings = deque(maxlen=256)

    def timing_summary(self):
        # Bounded even in unlimited mode. Also includes the unpublished stop
        # frame, which would otherwise be missing from journal statistics.
        records = list(self.recent_timings)
        keys = {k for r in records for k in r if k.endswith("_ms")}
        stages = {}
        for key in sorted(keys):
            values = sorted(r[key] for r in records if key in r)
            stages[key] = dict(n=len(values), median=round(median(values), 3),
                               p95=values[ceil(len(values) * .95) - 1], max=values[-1])
        return dict(frames=len(records), window=self.recent_timings.maxlen, stages=stages)

    def _notify_observer(self, method, *args):
        observer = self.observer
        if observer is None:
            return
        callback = getattr(observer, method, None)
        if callback is None:
            return
        try:
            callback(*args)
        except Exception as exc:
            self.errors.append(f"observer_{method}:{exc!r}")
            self.executor.halt("worker_error")

    def worker(self, fn):
        try:
            fn()
        except Exception as exc:
            self.errors.append(repr(exc))
            self.executor.halt("worker_error")

    def monitor(self):
        e = self.executor
        while not e.stopped.wait(.02) and e.check():
            now = monotonic()
            capture, decision = self.last_capture, self.last_decision
            if any(t is not None and now-t > e.cfg.gap for t in (capture, decision)):
                e.halt("stalled")
                self.stop_timing = {
                    "limit_ms": e.cfg.gap * 1000,
                    "capture_gap_ms": None if capture is None else (now - capture) * 1000,
                    "decision_gap_ms": None if decision is None else (now - decision) * 1000,
                }

    def collect(self, source):
        for index, at, frame, *details in source:
            if self.executor.stopped.is_set():
                return
            if frame is None:
                self.executor.halt("capture")
                return
            self.last_capture = monotonic()
            self.captured += 1
            if self.telemetry is not None:
                self.telemetry.capture()
            # Keep pixel timestamps attached to the image when Latest replaces
            # a pending frame. Never consult mutable capturer state on dequeue.
            timing = dict(details[0]) if details else {}
            published = perf_counter()
            finished = timing.pop("finished", None)
            if finished is not None:
                timing["handoff_ms"] = round((published - finished) * 1000, 3)
            self.frames.publish((index, at, frame, timing, published))
            if self.clips is not None:
                self.clips.capture(index, at, frame)
        # Preserve the final frame for a finite replay.
        while not self.executor.stopped.is_set():
            try:
                self.frames.put(None, timeout=.02)
                return
            except Full:
                pass

    def execute(self):
        e = self.executor
        while not e.stopped.is_set():
            try:
                row = self.intents.get(timeout=.02)
            except Empty:
                continue
            if row is None:
                return
            apply_start = perf_counter()
            started = monotonic()
            row["execute_at"] = started
            row["queue_ms"] = round(1000 * (started - row["decided"]), 2)
            previous = e.last_press
            row.pop("supply_pressed", None)
            row.pop("supply_press_time", None)
            row["sent"] = e.apply(row, row["time"], row["hp"])
            row["execute_done"] = monotonic()
            if "timing" in row:
                row["timing"]["dispatch_ms"] = row["queue_ms"]
                row["timing"]["apply_ms"] = elapsed(apply_start)
            # Early returns can leave the preceding action's last_press intact.
            if e.last_press is not None and e.last_press != previous and e.last_press >= row["time"]:
                row["press_time"] = e.last_press
            _supply_timings(row)
            if self.clips is not None:
                self.clips.execution(row)
            if self.telemetry is not None:
                self.telemetry.execution(row)
            if self.observer is not None:
                self._notify_observer("executed", row)

    def record(self):
        while True:
            item = self.images.get()
            if item is None:
                return
            self.save(*item)

    def _incident(self, kind, packet, reason, decision=None):
        index, at, frame = packet
        details = {k: decision[k] for k in ("patrol_bounds", "map_review", "minimap_terrain", "patrol_elapsed",
                                           "patrol_target", "reason") if isinstance(decision, dict) and k in decision}
        snapshot = frame.copy() if hasattr(frame, "copy") else frame
        self.incidents[kind] = (dict(frame=index, time=at, stop=reason, **details), snapshot)

    def decide(self):
        e = self.executor
        previous = getattr(self, "prior_index", 0)
        while not e.stopped.is_set():
            try:
                packet = self.frames.get(timeout=.02)
            except Empty:
                continue
            if packet is None:
                return
            dequeued = perf_counter()
            index, at, frame = packet[:3]
            timing, published = packet[3:] if len(packet) > 3 else ({}, dequeued)
            packet = packet[:3]
            timing["wait_ms"] = round((dequeued - published) * 1000, 3)
            timing["skipped"] = max(0, index - previous - 1)
            previous = index
            self.recent_timings.append(timing)
            with FrameWork(frame, timing, self.vision_pool) as work:
                work.yield_to_supply = getattr(e, "yield_to_supply", None)
                hp = timed("health_ms", self.health, frame)
                if hp is None or not e.hp_min < hp <= 100:
                    e.halt("health")
                    self._incident("incident", packet, "health")
                    valid = hp is not None and 0 <= hp <= 100
                    self.stop_timing = dict(frame=index, timing=timing, hp=hp if valid else None,
                                            status="health_low" if valid else "health_unreadable")
                    return
                update = self.take_settings() if callable(self.take_settings) else None
                if update is not None:
                    update.apply(self.pipeline, e)
                timed("prepare_ms", work.prepare, self.pipeline)
                if self.appearance is not None and timed("appearance_ms", self.appearance.poll, frame, at):
                    e.halt("appearance_alert")
                    self._incident("incident", packet, "appearance_alert")
                    self.stop_timing = dict(frame=index, timing=timing)
                    return
                if self.discovery is not None:
                    timed("discovery_ms", self.discovery.begin_frame, frame, at)
                timing["precheck_ms"] = elapsed(dequeued)
                decision = timed("pipeline_ms", self.pipeline.step, frame, at)
                if work.supply_requested_at is not None:
                    timing["supply_to_decision_ms"] = elapsed(work.supply_requested_at)
            timing["decision_work_ms"] = elapsed(dequeued)
            # The policy's check_age_ms can precede route, boundary and combat
            # work. Include that time even when the final row cannot be sent.
            timing["decision_age_ms"] = round((monotonic() - at) * 1000, 3)
            first_review = isinstance(decision, dict) and decision.get("map_review", {}).get("elapsed") == 0
            if self.pipeline.stop_reason:
                e.halt(self.pipeline.stop_reason)
                if first_review:
                    self._incident("map_review", packet, "map_review", decision)
                if self.pipeline.stop_reason != "deadline":
                    self._incident("incident", packet, self.pipeline.stop_reason, decision)
                if e.reason == self.pipeline.stop_reason and e.reason != "deadline":
                    self.stop_timing = {key: decision[key] for key in
                                        ("warning_ms", "detect_ms", "process_ms", "age_ms", "mp", "stock",
                                         "player_evidence", "localization", "minimap_terrain", "patrol_bounds")
                                        if isinstance(decision, dict) and key in decision}
                    self.stop_timing.update(frame=index, timing=timing, hp=hp)
                return
            now = monotonic()
            self.last_decision = now
            row = dict(decision, frame=index, time=at, decided=now, hp=hp, sent="superseded", timing=timing)
            if update is not None:
                notify_start = perf_counter()
                row["settings_applied"] = update.to_dict()
                self._notify_observer("settings_applied", index, row["settings_applied"])
                timing["settings_notify_ms"] = elapsed(notify_start)
            row["decision_ms"] = round(1000 * (now - at), 2)
            row["post_scan_ms"] = round(row["decision_ms"] - decision.get("age_ms", row["decision_ms"]), 2)
            grace = getattr(getattr(e, "cfg", None), "grace", None)
            level = self.load_budget.observe(row["decision_ms"], grace * 1000 if type(grace) in (int, float) else None)
            timing["load_level"] = level
            set_level = getattr(self.discovery, "set_load_level", None)
            if callable(set_level):
                set_level(level)
            remember_intent(row)
            self.rows.append(row)
            # The executor owns this mutable row as soon as publish() starts.
            # Preserve the original intent without delaying command dispatch.
            observed = self.observer is not None or self.telemetry is not None or self.review is not None
            intent = dict(row, timing=timing.copy()) if observed else None
            self.intents.publish_start = perf_counter()
            e.publish(row, self.intents)
            if observed and "publish_ms" in timing:
                intent["timing"]["publish_ms"] = timing["publish_ms"]
            if first_review:
                self._incident("map_review", packet, "map_review", decision)
            if self.telemetry is not None:
                if self.intents.replaced is not None:
                    self.telemetry.execution(self.intents.replaced)
                if update is not None:
                    self.telemetry.event("settings_applied", frame=index, **row["settings_applied"])
                self.telemetry.decision(intent)
            if self.accounting is not None:
                self.accounting.offer(frame, at, level)
            if self.review is not None:
                if self.clips is not None and self.intents.replaced is not None:
                    self.clips.execution(self.intents.replaced)
                self.review.decision(self.pipeline, intent, frame)
            self.intents.replaced = None
            if self.observer is not None:
                self._notify_observer("decision", intent, frame)
            try:
                self.images.put_nowait((index, frame))
            except Full:
                self.unsaved += 1

    def run(self, source):
        e = self.executor
        jobs = [self.monitor, self.execute, self.record, lambda: self.collect(source)]
        if self.discovery is not None:
            jobs.append(lambda: self.discovery.worker(e.stopped))
        threads = [Thread(target=self.worker, args=(fn,), daemon=True) for fn in jobs]
        for thread in threads:
            thread.start()
        try:
            self.decide()
        except KeyboardInterrupt:
            e.halt("manual")
            raise
        except Exception as exc:
            self.errors.append(repr(exc))
            e.halt("decision_error")
            raise
        finally:
            e.halt("finished")
            while threads[2].is_alive():
                try:
                    self.images.put(None, timeout=.05)
                    break
                except Full:
                    continue
            for thread in threads:
                thread.join(timeout=2)
            self.quiescent = not any(thread.is_alive() for thread in threads)
        if self.errors:
            raise RuntimeError(self.errors)
        return self.rows
