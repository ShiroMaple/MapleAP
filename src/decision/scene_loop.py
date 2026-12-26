"""Bounded capture -> inference -> actuator. No replay of a backlog."""
from queue import Empty, Full, Queue
from threading import Thread
from time import monotonic


class Latest(Queue):
    def __init__(self):
        super().__init__(1)

    def publish(self, value):
        # Single producer. A concurrent reader may already have taken the item.
        try:
            self.put_nowait(value)
        except Full:
            try:
                self.get_nowait()
            except Empty:
                pass
            self.put_nowait(value)


class SceneLoop:
    def __init__(self, executor, pipeline, health, save, *, appearance=None, discovery=None, observer=None):
        self.discovery = discovery
        self.executor, self.pipeline = executor, pipeline
        self.appearance = appearance
        self.health, self.save = health, save
        self.observer = observer
        self.frames, self.intents = Latest(), Latest()
        self.images = Queue(8)
        self.rows = []
        self.incidents = {}
        self.captured = self.unsaved = 0
        self.errors = []
        self.last_capture = self.last_decision = None
        self.stop_timing = {}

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
        for index, at, frame in source:
            if self.executor.stopped.is_set():
                return
            if frame is None:
                self.executor.halt("capture")
                return
            self.last_capture = monotonic()
            self.captured += 1
            self.frames.publish((index, at, frame))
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
            started = monotonic()
            row["execute_at"] = started
            row["queue_ms"] = round(1000 * (started - row["decided"]), 2)
            previous = e.last_press
            row["sent"] = e.apply(row, row["time"], row["hp"])
            row["execute_done"] = monotonic()
            # Early returns can leave the preceding action's last_press intact.
            if e.last_press is not None and e.last_press != previous and e.last_press >= row["time"]:
                row["press_time"] = e.last_press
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
        details = {k: decision[k] for k in ("patrol_bounds", "map_review", "patrol_elapsed",
                                           "patrol_target", "reason") if isinstance(decision, dict) and k in decision}
        snapshot = frame.copy() if hasattr(frame, "copy") else frame
        self.incidents[kind] = (dict(frame=index, time=at, stop=reason, **details), snapshot)

    def decide(self):
        e = self.executor
        while not e.stopped.is_set():
            try:
                packet = self.frames.get(timeout=.02)
            except Empty:
                continue
            if packet is None:
                return
            index, at, frame = packet
            hp = self.health(frame)
            if hp is None or not e.hp_min < hp <= 100:
                self._incident("incident", packet, "health")
                e.halt("health")
                return
            if self.appearance is not None and self.appearance.poll(frame, at):
                self._incident("incident", packet, "appearance_alert")
                e.halt("appearance_alert")
                return
            if self.discovery is not None:
                self.discovery.begin_frame(frame, at)
            decision = self.pipeline.step(frame, at)
            if isinstance(decision, dict) and decision.get("map_review", {}).get("elapsed") == 0:
                self._incident("map_review", packet, "map_review", decision)
            if self.pipeline.stop_reason:
                if self.pipeline.stop_reason != "deadline":
                    self._incident("incident", packet, self.pipeline.stop_reason, decision)
                e.halt(self.pipeline.stop_reason)
                if e.reason == "stale_result":
                    self.stop_timing = {key: decision[key] for key in
                                        ("warning_ms", "detect_ms", "process_ms", "age_ms") if key in decision}
                return
            now = monotonic()
            self.last_decision = now
            row = dict(decision, frame=index, time=at, decided=now, hp=hp, sent="superseded")
            row["decision_ms"] = round(1000 * (now - at), 2)
            row["post_scan_ms"] = round(row["decision_ms"] - decision.get("age_ms", row["decision_ms"]), 2)
            self.rows.append(row)
            # The executor owns this mutable row as soon as publish() starts.
            # Preserve the original intent without delaying command dispatch.
            intent = row.copy() if self.observer is not None else None
            e.publish(row, self.intents)
            if intent is not None:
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
        if self.errors:
            raise RuntimeError(self.errors)
        return self.rows
