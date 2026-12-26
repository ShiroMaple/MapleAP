"""A desktop session keeps identity and cooldowns, never a stale game command."""
from __future__ import annotations

from tools.patrol_assist import make_support, restore_support


class StartupHandoff(RuntimeError):
    """Foreground lost before the input thread or automatic timer started."""

    def __init__(self, reason, support):
        super().__init__(reason)
        self.reason = reason
        self.support = support


class AutomaticSession:
    def __init__(self, observer, profile, loadout, window, pid):
        self.observer = observer
        self.identity = (profile, loadout["job"]["job"], loadout["character"]["character"],
                         window, pid)
        self.previous = getattr(observer, "resume_support", None)
        # Reject a different window before even requesting activation.
        restore_support(self.previous, *self.identity, None)
        # The visible console transfers focus before spawning its worker. A
        # switch away during process startup is already a real focus loss.
        self.focused_once = bool(self.previous and self.previous.get("foreground_prepared") is True)
        self.started = False

    def check(self, reason):
        if not self.started:
            if reason is None:
                self.focused_once = True
            elif reason == "paused" or (reason == "focus" and self.focused_once):
                # Intentional stops and genuine defocus use the same handoff.
                # Ordinary startup faults never arm another input process.
                self.handoff(reason)
        return reason

    def handoff(self, reason):
        state = self.previous or make_support(*self.identity, None, None)
        raise StartupHandoff(reason, state)

    def wait_read_only(self, guard, pump):
        # Clicking the console gives it focus. A dry run must not steal focus or
        # start making decisions while the player is in another application.
        if guard() != "focus":
            return
        self.observer.event("await_focus")
        while guard() == "focus":
            pump(.05)

    def bind(self, actor):
        timers = getattr(actor, "timers", None)
        actor.last_cast = restore_support(self.previous, *self.identity, timers)
        if timers is not None:
            actor.ready = max(actor.ready, timers.blocked_until)
        if actor.last_cast is not None:
            actor.ready = max(actor.ready, actor.last_cast + actor.repeat_sec)
        self.started = True

    def receipt(self, actor, rows):
        from src.decision.exit_hide import last_attack_time
        return make_support(*self.identity, getattr(actor, "timers", None),
                            last_attack_time(actor, rows))
