"""Accept an attended jump request on the same input thread as the V15 planner."""
from __future__ import annotations

from tools.manual_jump import ManualJumpRunner


class _Interrupted(Exception):
    """A guard revoked input between the last tick and the physical press."""


class _MacroKeys:
    """Run the shared manual sequence with the executor's lock and release semantics."""

    def __init__(self, actor, cfg):
        self.actor = actor
        self.jump = cfg["jump_key"]
        self.held = set()

    def blocked(self):
        actor = self.actor
        if not actor.check():
            return True
        row = actor.latest
        return (row is None or row.get("supply") or row.get("travel")
                or row.get("phase") != "combat" or row.get("reason") == "map_review"
                or not 0 <= actor.clock() - row["time"] <= actor.cfg.gap)

    def wait(self, seconds):
        # The scene watchdog and the stop button signal this event. Normal
        # changes to the predicted target do not cancel a physical jump.
        return self.actor.stopped.wait(seconds)

    def key_down(self, key):
        e = self.actor
        with e.lock:
            if self.blocked():
                raise _Interrupted
            now = e.clock()
            if key == self.jump and (e.latest is not e.processing
                                     or now - e.processing["time"] > e.cfg.grace):
                raise _Interrupted
            self.held.add(key)
            e.keys.key_down(key)
            e.last_press = now
            if key == self.jump:
                e.processing["jump_press_time"] = now
            else:
                e.processing["attack_press_time"] = e.last_cast = now
                e.ready = now + e.macro.cfg["repeat_sec"]

    def key_up(self, key):
        e = self.actor
        with e.lock:
            # halt() already released every synthesized key. In particular,
            # never send a speculative release for a physically held key.
            if key in self.held:
                self.held.remove(key)
                if not e.stopped.is_set():
                    e.keys.key_up(key)


class AssistedInput:
    """An optional physical trigger has priority over automatic attacks and buffs."""
    macro = None

    def enable_macros(self, cfg, read_trigger):
        self.read_trigger = read_trigger
        bridge = _MacroKeys(self, cfg)
        self.macro = ManualJumpRunner(bridge, cfg, bridge.blocked, bridge.wait, clock=self.clock)

    def apply(self, row, at, hp):
        if self.macro is None:
            return super().apply(row, at, hp)
        # Keep the final health guard ahead of both the physical override and
        # any inherited fast path (including a queued potion).
        if hp is None or not self.hp_min < hp <= 100:
            return self.halt("health")
        mode = self.read_trigger()
        if (mode and not row.get("travel") and not row.get("supply")
                and row.get("phase") == "combat" and row.get("action") != "pause"
                and row.get("reason") != "map_review"):
            return self._manual_throw(mode, row, at)
        return super().apply(row, at, hp)

    def _manual_throw(self, mode, row, at):
        with self.lock:
            if not self.check():
                return self.reason
            if self.latest is not row or not 0 <= self.clock() - at <= self.cfg.grace:
                return "superseded"
            self.release_move("macro")
            self.last_press = self.pending = self.prepared_for = self.candidate = None
            self.previous = self.burst_anchor = None
            now = self.clock()
            if now >= row.get("valid_until", float("inf")):
                return "phase_end"
            if (now < max(self.ready, self.food_ready, self.macro.next_due)
                    or (self.buffs and now < self.timers.blocked_until)):
                return "macro_cooldown"
            self.processing = row
            self.active = "macro"
            row.update(throw_mode=mode, cast_mode="high" if mode == "high" else "low",
                       cast_reason="manual_trigger")
        try:
            _, stamp = self.macro.fire(mode)
        except _Interrupted:
            stamp = None
        finally:
            with self.lock:
                self.active = None
        if stamp is None:
            row["combo_cancel_reason"] = self.reason or "interrupted"
            return self.reason or "macro_cancelled"
        return "macro_" + mode
