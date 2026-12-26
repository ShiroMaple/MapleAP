"""Issue one decision at a time and bind its input authority to that call."""

from collections.abc import Callable
from threading import Lock, Timer, get_ident
from time import monotonic

from src.decision.grinding import Action, Decision
from src.decision.resources import Resource


class MovementHold:
    """Hold a movement direction until fresh evidence stops renewing its deadline."""

    def __init__(self, hold: Callable[[str], None], release: Callable[[], None]) -> None:
        self._hold = hold
        self._release = release
        self._lock = Lock()
        self._timer: Timer | None = None
        self._deadline = 0.0
        self._direction: str | None = None

    def renew(self, direction: str, deadline: float) -> None:
        with self._lock:
            if deadline <= monotonic():
                self._cancel_locked()
                return
            if direction != self._direction:
                self._hold(direction)
                self._direction = direction
            if self._timer is None or deadline < self._deadline:
                self._schedule(deadline)
            self._deadline = deadline

    def cancel(self) -> None:
        with self._lock:
            self._cancel_locked()

    def _schedule(self, deadline: float) -> None:
        if self._timer is not None:
            self._timer.cancel()
        timer = Timer(max(0.0, deadline - monotonic()), lambda: self._expire(timer))
        self._timer = timer
        timer.daemon = True
        timer.start()

    def _expire(self, timer: Timer) -> None:
        with self._lock:
            if timer is not self._timer:
                return
            if monotonic() < self._deadline:
                self._schedule(self._deadline)
            else:
                self._cancel_locked()

    def _cancel_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._direction is not None:
            self._direction = None
            self._release()


class Execution:
    """Authorize only the current action thread, while its evidence is usable."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._release = release
        self._permit: tuple[int, Callable[[], bool]] | None = None
        self._last_frame: int | None = None
        self._recovery_attempt: str | None = None

    def permits_input(self) -> bool:
        permit = self._permit
        return bool(permit is not None and get_ident() == permit[0] and permit[1]())

    def interrupt(self) -> None:
        self._permit = None
        self._release()

    def dispatch(
        self,
        decision: Decision,
        sequence: int,
        *,
        allowed: Callable[[], bool],
        perform: Callable[[Decision], None],
        alert: Callable[[Resource], None],
    ) -> bool:
        if decision.release_input:
            self.interrupt()
        for resource in decision.alerts:
            alert(resource)
        if decision.action is Action.HOLD or self._last_frame == sequence or not allowed():
            return False
        if decision.action is Action.RECOVER and self._recovery_attempt == decision.target:
            return False

        self._last_frame = sequence
        if decision.action is Action.RECOVER:
            self._recovery_attempt = decision.target

        self._permit = (get_ident(), allowed)
        try:
            if not self.permits_input():
                return False
            perform(decision)
        except Exception:
            self.interrupt()
            raise
        finally:
            self._permit = None
        return True
