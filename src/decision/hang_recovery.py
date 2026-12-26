from typing import Optional


class HangRecovery:
    def __init__(self, confirm_frames: int, timeout: float) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        if timeout < 0:
            raise ValueError("timeout must be >= 0")
        self.confirm_frames = confirm_frames
        self.timeout = timeout
        self._reset()

    def _reset(self) -> None:
        self._state = "idle"
        self._hang_count = 0
        self._land_count = 0
        self._climbed = False
        self._limit: Optional[float] = None

    def _timeout_hit(self, now: float, deadline: Optional[float]) -> bool:
        if self._limit is None:
            self._limit = now + self.timeout
        if deadline is not None:
            self._limit = min(self._limit, deadline)
        if now >= self._limit:
            self._state = "hang_timeout"
            return True
        return False

    def step(
        self,
        now: float,
        hanging: bool,
        supported: bool,
        deadline: Optional[float] = None,
    ) -> Optional[str]:
        if self._state == "hang_timeout":
            return "hang_timeout"

        is_hanging = bool(hanging) and not bool(supported)
        is_supported = bool(supported)

        if self._state == "idle" and not is_hanging:
            return None

        if self._climbed and self._timeout_hit(now, deadline):
            return "hang_timeout"

        if is_hanging:
            if not self._climbed and self._timeout_hit(now, deadline):
                return "hang_timeout"
            self._land_count = 0
            if self._state == "climb":
                return "climb"
            self._hang_count += 1
            if self._hang_count >= self.confirm_frames:
                self._state = "climb"
                self._climbed = True
                return "climb"
            self._state = "confirm_hang"
            return "confirm_hang"

        self._hang_count = 0
        if not self._climbed:
            self._reset()
            return None

        self._state = "wait_landing"
        if is_supported:
            self._land_count += 1
            if self._land_count >= self.confirm_frames:
                self._reset()
                return "landed"
        else:
            self._land_count = 0
        return "wait_landing"
