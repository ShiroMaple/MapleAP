"""Bounded execution adapter. Pulses are interruptible while new observations arrive."""
from threading import Event, RLock
from time import monotonic
from src.decision.session_recovery import TRANSIENT


class SceneExecution:
    def __init__(self, keys, bindings, timing, settings, guard, deadline, hp_min, clock=monotonic):
        self.keys, self.guard, self.clock = keys, guard, clock
        self.bindings = {k: bindings[k] for k in ("left", "right", "attack")}
        if not all(self.bindings.values()) or len(set(self.bindings.values())) != 3:
            raise ValueError("Invalid keybindings")
        self.deadline, self.hp_min, self.cfg = deadline, hp_min, settings
        self.turn = timing["down_time_min"]
        self.strike = timing["down_time_mean"]
        self.move = timing["down_time_max"]
        if not 0 < self.turn <= self.strike <= self.move < settings.grace or not (
                type(hp_min) in (int, float) and 0 <= hp_min < 100):
            raise ValueError("Unsafe pulse or HP threshold")
        self.pending = self.reason = None
        self.ready = float("-inf")
        self.stopped = Event()
        self.lock = RLock()
        self.cancel = Event()
        self.latest = self.active = self.last_press = self.processing = None
        self.turn_done = None

    def publish(self, row, channel):
        with self.lock:
            self.latest = row
            if self.active and (row["action"] == "pause" or
                                (self.active in ("left", "right") and self.active != row["side"])):
                self.cancel.set()
            channel.publish(row)

    def halt(self, reason):
        with self.lock:
            # A late watchdog or capture miss must not win over a terminal
            # interlock that arrived on another worker during shutdown.
            if not self.reason or (self.reason in TRANSIENT and reason not in TRANSIENT and reason != "finished"):
                self.reason = reason
            self.stopped.set()
            self.cancel.set()
            self.keys.release_all()
        return self.reason

    def check(self):
        if self.stopped.is_set():
            return False
        try:
            reason = "deadline" if self.clock() >= self.deadline else self.guard()
        except Exception:
            reason = "guard_error"
        if reason:
            self.halt(reason)
            return False
        return True

    def tap(self, action, duration, at):
        key = self.bindings[action]
        try:
            with self.lock:
                if not self.check():
                    return self.reason
                if not 0 <= self.clock()-at <= self.cfg.grace:
                    return self.halt("expired")
                if self.latest is not None and self.latest is not self.processing:
                    self.pending = None
                    return "superseded"
                self.cancel.clear()
                self.active = action
                self.last_press = self.clock()
                self.keys.key_down(key)
            self.cancel.wait(duration)
        finally:
            with self.lock:
                self.keys.key_up(key)
                self.active = None
        return self.reason or action

    def apply(self, row, at, hp):
        self.processing = row
        self.last_press = None
        if not self.check():
            return self.reason
        if hp is None or not self.hp_min < hp <= 100:
            return self.halt("health")
        action, side = row["action"], row["side"]
        pending, self.pending = self.pending, None
        if action == "pause" or not row.get("platform"):
            return "idle"
        if side not in ("left", "right"):
            return "idle"
        ref = row["platform"]
        room = ref["x"]-ref["left"] if side == "left" else ref["right"]-ref["x"]
        if room <= self.cfg.margin:
            return "edge"
        if action == side:
            return self.tap(side, self.move, at)
        if not row["eligible"] or self.clock() < self.ready:
            return "idle"
        if pending and self.turn_done is not None and at < self.turn_done and pending[0] == side:
            self.pending = pending
            return "await_fresh"
        if pending and pending[0] == side and 0 < at-pending[1] <= self.cfg.grace:
            self.ready = self.clock()+self.cfg.cooldown
            return self.tap("attack", self.strike, at)
        if action == "attack":
            self.pending = side, at
            result = self.tap(side, self.turn, at)
            if self.latest is not None:
                self.turn_done = self.clock()
            return result
        return "idle"
