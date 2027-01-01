"""Shared staged Jump+Attack execution primitive for automated and manual jump-throws.

Callers retain ownership of locking, frame/state validation, delay sampling,
interrupt policy, timeout policy, and logging. This module owns only the
key-press sequence:

    jump down -> relative takeoff delay -> attack down -> hold -> reverse release
"""

from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Callable, List, Optional

SHORT_COMBO_SLACK_MS = 50


def _finite_number(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


@dataclass
class JumpSequenceResult:
    completed: bool
    aborted_stage: Optional[str] = None
    jump_press_time: Optional[float] = None
    attack_press_time: Optional[float] = None
    delay_ms: Optional[float] = None


class JumpSequence:
    """Staged jump-throw key primitive with guaranteed reverse-order release."""

    def __init__(
        self,
        keys,
        jump_key: str,
        attack_key: str,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
            not isinstance(jump_key, str)
            or not isinstance(attack_key, str)
            or not jump_key
            or not attack_key
            or jump_key == attack_key
        ):
            raise ValueError("Invalid jump sequence keys")
        self.keys = keys
        self.jump_key = jump_key
        self.attack_key = attack_key
        self.clock = clock
        self.held: List[str] = []
        self.start: Optional[float] = None
        self.attack_press_time: Optional[float] = None
        self.delay_ms: Optional[float] = None

    def press_jump(self) -> float:
        self.held.append(self.jump_key)
        start = self.clock()
        self.start = start
        self.keys.key_down(self.jump_key)
        return start

    def wait_delay(self, delay_ms: float, wait: Callable[[float], object]) -> float:
        if self.start is None:
            raise RuntimeError("Jump has not started")
        if not _finite_number(delay_ms) or delay_ms < 0:
            raise ValueError("Invalid jump delay")
        self.delay_ms = float(delay_ms)
        remaining = max(0, delay_ms / 1000 - (self.clock() - self.start))
        wait(remaining)
        return remaining

    def press_attack(self, pressed_at: Optional[float] = None) -> float:
        if self.start is None:
            raise RuntimeError("Jump has not started")
        now = self.clock() if pressed_at is None else pressed_at
        self.attack_press_time = now
        self.held.append(self.attack_key)
        self.keys.key_down(self.attack_key)
        return now

    def hold(self, hold_sec: float, wait: Callable[[float], object]) -> None:
        if not _finite_number(hold_sec) or hold_sec < 0:
            raise ValueError("Invalid attack hold duration")
        wait(hold_sec)

    def release(self) -> List[str]:
        keys = list(reversed(self.held))
        self.held.clear()
        released: List[str] = []
        first_error = None
        for key in keys:
            try:
                self.keys.key_up(key)
                released.append(key)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return released


def run_jump_sequence(
    keys,
    jump_key: str,
    attack_key: str,
    delay_ms: float,
    hold_ms: float,
    wait: Callable[[float], object],
    *,
    clock: Callable[[], float] = monotonic,
    before_jump: Optional[Callable[[], bool]] = None,
    before_attack: Optional[Callable[[], bool]] = None,
    timeout_ms: Optional[float] = None,
    confirm_attack_time: bool = False,
) -> JumpSequenceResult:
    """Execute one complete jump-throw sequence using the staged primitive."""
    if not _finite_number(delay_ms) or delay_ms < 0:
        raise ValueError("Invalid jump delay")
    if not _finite_number(hold_ms) or hold_ms <= 0:
        raise ValueError("Invalid attack hold duration")
    if timeout_ms is not None and (not _finite_number(timeout_ms) or timeout_ms <= 0):
        raise ValueError("Invalid jump timeout")

    seq = JumpSequence(keys, jump_key, attack_key, clock=clock)
    try:
        if before_jump is not None and not before_jump():
            return JumpSequenceResult(False, "before_jump")
        start = seq.press_jump()
        seq.wait_delay(delay_ms, wait)
        if before_attack is not None and not before_attack():
            return JumpSequenceResult(False, "before_attack", jump_press_time=start, delay_ms=delay_ms)
        now = clock()
        if now < start:
            return JumpSequenceResult(False, "clock", jump_press_time=start, delay_ms=delay_ms)
        if timeout_ms is not None and now - start > timeout_ms / 1000:
            return JumpSequenceResult(False, "timeout", jump_press_time=start, delay_ms=delay_ms)
        attack_at = seq.press_attack(now)
        if confirm_attack_time:
            # A guarded input backend can spend time verifying focus inside
            # key_down. Start a strict repeat interval only after it returns.
            attack_at = clock()
        seq.hold(hold_ms / 1000, wait)
        return JumpSequenceResult(
            True,
            None,
            jump_press_time=start,
            attack_press_time=attack_at,
            delay_ms=delay_ms,
        )
    finally:
        seq.release()
