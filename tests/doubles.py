"""Shared test doubles for application input."""

from src.input.base import BaseInput


class RecordingInput(BaseInput):
    """Captures exact keyboard & mouse events cleanly for verification."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, set[str]]] = []
        self.clicks: list[tuple[int, int, str]] = []
        self.held: set[str] = set()

    def key_down(self, key: str) -> None:
        self.held.add(key)
        self.events.append(("down", key, set(self.held)))

    def key_up(self, key: str) -> None:
        self.held.discard(key)
        self.events.append(("up", key, set(self.held)))

    def press(self, key: str, down_time=None) -> None:
        self.key_down(key)
        self.key_up(key)

    def click(self, target, button="left") -> None:
        self.clicks.append((int(target[0]), int(target[1]), str(button)))

    def release_all(self) -> None:
        for k in list(self.held):
            self.key_up(k)
