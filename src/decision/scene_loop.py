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
    def __init__(self, executor, pipeline, health, save):
        self.executor, self.pipeline = executor, pipeline
        self.health, self.save = health, save
        self.frames, self.intents = Latest(), Latest()
        self.images = Queue(8)
        self.rows = []
        self.captured = self.unsaved = 0
        self.errors = []
        self.last_capture = self.last_decision = None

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
            if any(t is not None and now-t > e.cfg.gap for t in (self.last_capture, self.last_decision)):
                e.halt("stalled")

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
            row["sent"] = e.apply(row, row["time"], row["hp"])
            if e.last_press is not None:
                row["press_time"] = e.last_press

    def record(self):
        while True:
            item = self.images.get()
            if item is None:
                return
            self.save(*item)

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
                e.halt("health")
                return
            decision = self.pipeline.step(frame, at)
            if self.pipeline.stop_reason:
                e.halt(self.pipeline.stop_reason)
                return
            now = monotonic()
            self.last_decision = now
            row = dict(decision, frame=index, time=at, decided=now, hp=hp, sent="superseded")
            self.rows.append(row)
            e.publish(row, self.intents)
            try:
                self.images.put_nowait((index, frame))
            except Full:
                self.unsaved += 1

    def run(self, source):
        e = self.executor
        jobs = [self.monitor, self.execute, self.record, lambda: self.collect(source)]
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
