"""Opt-in game frame sharing for diagnostics. No extra grabs, OCR or input."""
from __future__ import annotations

import threading
from time import monotonic, time

from src.core.game_profiles import calibration_id, game_version
from src.telemetry import storage, view

_INTERVAL = 3.0
_current = None


def _cn_crop(frame, profile):
    from src.vision import classic_hud as hud
    client = hud._normalize_client_frame(frame, profile)
    if client is None:
        return
    mm = profile["vision"]["minimap"]
    box = hud._detect_minimap_canvas(client, mm)
    if box is None:
        return
    x, y, w, h = box
    # Include the header and border, using this client's calibrated margins.
    left, top, width, height = mm["widget_bounds"]
    _, _, old_w, old_h = mm["manual_bounds"]
    widget = (left, top, width + w - old_w, height + h - old_h)
    if x < left or y < top or x + w > left + widget[2] or y + h > top + widget[3]:
        return
    return hud._crop(client, widget)


class Publisher:
    """Drop busy frames. Hold at most one reference to an existing capture."""

    def __init__(self, folder, token, profile):
        self.folder, self.token, self.profile = folder, token, profile
        self.reader = None
        self.next_at = 0.
        self.pending = None
        self.wake = threading.Event()
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="MapleAP-View", daemon=True)
        self.thread.start()

    def offer(self, frame, backend, profile):
        now = monotonic()
        if (self.closed or now < self.next_at or self.pending is not None
                or profile.get("profile_name") != calibration_id(self.profile)
                or profile.get("game_version") != game_version(self.profile)):
            return
        self.next_at = now + _INTERVAL
        # MSS can contain other windows over the game. Never retain its pixels.
        if backend not in ("PrintWindow", "ScreenCaptureKit"):
            frame = None
        self.pending = (frame, profile, time())
        self.wake.set()

    def close(self):
        self.closed = True
        self.wake.set()

    def _crop(self, frame, profile):
        version = profile.get("game_version")
        if version == "classic_cn" and self.profile == version:
            return _cn_crop(frame, profile)
        if version == "mscw" and self.profile in ("mscw", "mscw_classic", "mscw_modern"):
            from src.decision.patrol_bounds import MinimapReader
            if self.reader is None:
                self.reader = MinimapReader(self.profile)
            return self.reader.widget(frame)

    def _write(self, frame, profile, at):
        import cv2
        grant = view.authorized(self.folder, self.token, self.profile)
        if not grant:
            self.close()
            return
        # The macOS capturer passes a ConfigManager. Never copy its
        # configuration tree in the capture loop or take an arbitrary window.
        if not isinstance(profile, dict):
            profile = profile.raw
        if profile.get("profile_name") != calibration_id(self.profile):
            return
        width, height = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
        if frame is not None and (frame.shape != (height, width, 3) or frame.dtype != "uint8"):
            return
        for region in view.REGIONS:
            if region == "game" and grant["region"] != "game":
                continue
            data = b"window_only"
            if frame is not None:
                try:
                    picture = self._crop(frame, profile) if region == "minimap" else frame
                    if picture is None:
                        data = b"minimap_not_visible"
                    else:
                        ok, png = cv2.imencode(".png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        data = png.tobytes() if ok else b"frame_unavailable"
                except Exception:
                    data = b"frame_unavailable"
            if not self.closed:
                view.publish(self.folder, grant, region, at, data)

    def _run(self):
        while not self.closed:
            self.wake.wait()
            self.wake.clear()
            if self.closed:
                break
            try:
                self._write(*self.pending)
            except Exception:
                pass  # Never affect the game if storage or encoding fails.
            finally:
                self.pending = None


def set_view(token, profile):
    """Only the desktop or its private child process may attach a capture tap."""
    global _current
    previous, _current = _current, None
    if previous is not None:
        previous.close()
    if token and view.RUN_ID.fullmatch(token) and profile in view.PROFILES:
        _current = Publisher(storage.observation_dir(), token, profile)


def offer(frame, backend, profile):
    active = _current
    if active is not None:
        try:
            active.offer(frame, backend, profile)
        except Exception:
            pass  # An optional observer cannot change capture success.
