"""Offline tests for minimap patrol bounds storage, validation, and local editor."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import pytest

from src.core.config import config as global_config
from src.core.context import context as global_context
from src.decision import patrol_bounds as pb
from src.decision.patrol_bounds import (
    Bounds,
    MiniSample,
    MinimapReader,
    load_bounds,
    save_bounds,
    validate_bounds,
)
from tools import patrol_bounds_editor as editor

PROFILE = "mscw_classic"
CHAR_A = "assassin_main"
CHAR_B = "other_char"
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "recordings_assassin" / "record_20261223_020549"


def _settings(**overrides) -> dict:
    base = {
        "enabled": True,
        "start_y_tolerance_px": 1.5,
        "default_tolerance_px": 2,
        "min_width_px": 6,
        "max_tolerance_px": 8,
        "editor_timeout_sec": 5.0,
        "recover_timeout_sec": 4.0,
        "lost_timeout_sec": 1.0,
        "turn_margin_px": 1.5,
        "same_layer_y_px": 5,
        "pixels_per_minimap_px": 16.0,
    }
    base.update(overrides)
    return base


def _load_real_frame(name: str) -> np.ndarray:
    path = SAMPLE_DIR / name
    if not path.is_file():
        pytest.skip(f"Missing real sample frame: {path}")
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


def _synthetic_sample(
    *,
    width: int = 155,
    height: int = 205,
    xy: tuple[float, float] = (50.5, 86.5),
    sig_fill: float = 100.0,
    sig_cols: slice = slice(0, 10),
    sig_shape: tuple[int, int] = (34, 103),
) -> MiniSample:
    crop = np.full((height, width, 3), 24, dtype=np.uint8)
    sig = np.zeros(sig_shape, dtype=np.float32)
    sig[:, sig_cols] = sig_fill
    return MiniSample(crop=crop, xy=xy, signature=sig)


def _http_request(
    url: str,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    host_override: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port
    assert port is not None
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host_override if host_override is not None else f"{host}:{port}")
        req_headers = dict(headers or {})
        if body is not None:
            req_headers.setdefault("Content-Length", str(len(body)))
        for k, v in req_headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def _extract_token(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


def test_real_samples_reader_and_global_isolation(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    prev_profile = global_config.get("active_profile")
    prev_rect = global_context.minimap_rect
    prev_map_id = global_context.minimap_map_id

    reader = MinimapReader(PROFILE)
    s1 = reader.read(_load_real_frame("1.jpg"))
    s1621 = reader.read(_load_real_frame("1621.jpg"))
    s1644 = reader.read(_load_real_frame("1644.jpg"))

    assert s1 is not None and s1621 is not None and s1644 is not None
    assert s1.crop.shape == (205, 155, 3)
    assert s1.xy[1] == pytest.approx(86.5)
    assert s1621.xy[1] == pytest.approx(86.5)
    assert s1644.xy[1] == pytest.approx(90.5)
    assert reader.same_map(s1, s1621)
    assert reader.same_map(s1, s1644)

    # Different crop size or different header must never match.
    other_size = MiniSample(crop=s1.crop[:-1, :, :].copy(), xy=s1.xy, signature=s1.signature.copy())
    assert not reader.same_map(s1, other_size)
    other_sig = s1.signature.copy()
    other_sig[:10, :40] = 100.0 - other_sig[:10, :40]
    other_map = MiniSample(crop=s1.crop.copy(), xy=s1.xy, signature=other_sig)
    assert not reader.same_map(s1, other_map)

    # Reader must not disturb global config/context or populate global map caches.
    assert global_config.get("active_profile") == prev_profile
    assert global_context.minimap_rect == prev_rect
    assert global_context.minimap_map_id == prev_map_id
    assert not (tmp_path / "config" / "maps" / PROFILE).exists()
    assert reader.read(np.zeros((100, 100, 3), dtype=np.uint8)) is None
    assert reader.read(None) is None


def test_real_samples_save_load_and_step_isolation(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    reader = MinimapReader(PROFILE)
    s1 = reader.read(_load_real_frame("1.jpg"))
    s1621 = reader.read(_load_real_frame("1621.jpg"))
    s1644 = reader.read(_load_real_frame("1644.jpg"))
    assert s1 is not None and s1621 is not None and s1644 is not None

    cfg = _settings()
    assert load_bounds(PROFILE, CHAR_A, s1, cfg) is None

    main_bounds = Bounds(left=35.0, right=105.0, y=s1.xy[1], tolerance=2.0)
    saved_path = save_bounds(PROFILE, CHAR_A, s1, main_bounds, cfg)
    assert saved_path.is_file()
    assert saved_path.is_relative_to(tmp_path / "config" / "maps" / "patrol_bounds")
    assert not list(saved_path.parent.glob("*.tmp"))

    # Same map, same platform height (1621.jpg at y=86.5) loads cleanly.
    assert load_bounds(PROFILE, CHAR_A, s1621, cfg) == main_bounds
    # Lower step (1644.jpg at y=90.5) must not reuse main platform bounds.
    assert load_bounds(PROFILE, CHAR_A, s1644, cfg) is None
    # Different character must not reuse bounds.
    assert load_bounds(PROFILE, CHAR_B, s1, cfg) is None
    # Different profile must not reuse bounds.
    assert load_bounds("mscw", CHAR_A, s1, cfg) is None

    # Save step separately and confirm both coexist independently.
    step_bounds = Bounds(left=70.0, right=120.0, y=s1644.xy[1], tolerance=3.0)
    step_path = save_bounds(PROFILE, CHAR_A, s1644, step_bounds, cfg)
    assert step_path != saved_path
    assert load_bounds(PROFILE, CHAR_A, s1, cfg) == main_bounds
    assert load_bounds(PROFILE, CHAR_A, s1644, cfg) == step_bounds


def test_validate_bounds_rejects_invalid_cases():
    sample = _synthetic_sample(xy=(50.5, 86.5))
    cfg = _settings()

    validate_bounds(sample, Bounds(left=20.0, right=80.0, y=86.5, tolerance=2.0), cfg)

    invalid_cases = [
        Bounds(left=-1.0, right=80.0, y=86.5, tolerance=2.0),
        Bounds(left=20.0, right=156.0, y=86.5, tolerance=2.0),
        Bounds(left=60.0, right=60.0, y=86.5, tolerance=2.0),
        Bounds(left=49.0, right=54.0, y=86.5, tolerance=2.0),  # width 5 < min_width_px 6
        Bounds(left=20.0, right=80.0, y=86.5, tolerance=-0.1),
        Bounds(left=20.0, right=80.0, y=86.5, tolerance=8.5),  # > max_tolerance_px 8
        Bounds(left=20.0, right=80.0, y=90.5, tolerance=2.0),  # dy 4.0 > 1.5
        Bounds(left=52.0, right=80.0, y=86.5, tolerance=2.0),  # player outside left
        Bounds(left=20.0, right=49.0, y=86.5, tolerance=2.0),  # player outside right
    ]
    for bad in invalid_cases:
        with pytest.raises(ValueError):
            validate_bounds(sample, bad, cfg)


def test_load_bounds_rejects_size_map_out_of_range_and_ambiguity(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings()

    s_main = _synthetic_sample(xy=(50.5, 86.5), sig_cols=slice(0, 12))
    save_bounds(PROFILE, CHAR_A, s_main, Bounds(left=30.0, right=80.0, y=86.5, tolerance=2.0), cfg)

    # Size mismatch, map mismatch, and current player outside saved range.
    assert load_bounds(PROFILE, CHAR_A, _synthetic_sample(width=154, xy=(50.5, 86.5), sig_cols=slice(0, 12)), cfg) is None
    assert load_bounds(PROFILE, CHAR_A, _synthetic_sample(xy=(50.5, 86.5), sig_cols=slice(20, 40)), cfg) is None
    assert load_bounds(PROFILE, CHAR_A, _synthetic_sample(xy=(90.0, 86.5), sig_cols=slice(0, 12)), cfg) is None

    # Save a second nearby platform height; query between them is ambiguous and must return None.
    s_near = _synthetic_sample(xy=(50.5, 88.0), sig_cols=slice(0, 12))
    save_bounds(PROFILE, CHAR_A, s_near, Bounds(left=25.0, right=75.0, y=88.0, tolerance=2.0), cfg)
    s_mid = _synthetic_sample(xy=(50.5, 87.2), sig_cols=slice(0, 12))
    assert load_bounds(PROFILE, CHAR_A, s_mid, cfg) is None

    # At the left edge only the second range covers this player.
    s_edge = _synthetic_sample(xy=(27.0, 87.2), sig_cols=slice(0, 12))
    assert load_bounds(PROFILE, CHAR_A, s_edge, cfg).left == 25.0


def test_load_bounds_ignores_corrupted_file(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings()
    sample = _synthetic_sample(xy=(50.5, 86.5))
    path = save_bounds(PROFILE, CHAR_A, sample, Bounds(left=30.0, right=80.0, y=86.5, tolerance=2.0), cfg)
    path.write_text("{not valid json", encoding="utf-8")
    assert load_bounds(PROFILE, CHAR_A, sample, cfg) is None


def test_editor_html_security_and_save_flow(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample = _synthetic_sample(xy=(50.5, 86.5))
    cfg = _settings(editor_timeout_sec=5.0)

    # Confirm HTML is self-contained (zero external URLs) and enforces >=12px fonts.
    html_text = Path(editor._HTML_PATH).read_text(encoding="utf-8")
    assert not re.search(r"https?://", html_text)
    font_sizes = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)px", html_text)]
    assert font_sizes and min(font_sizes) >= 12.0

    opened_urls: list[str] = []
    client_errors: list[BaseException] = []

    def fake_open(url: str, new: int = 0) -> bool:
        opened_urls.append(url)
        token = _extract_token(url)

        def drive() -> None:
            try:
                assert url.startswith("http://127.0.0.1:")
                # Token, Host, Origin, Fetch-Site, and body-size guards.
                st, _, _ = _http_request(url, "GET", "/")
                assert st == 403
                st, _, _ = _http_request(url, "GET", f"/?token={token}", host_override="evil.example")
                assert st == 403
                st, _, _ = _http_request(
                    url,
                    "GET",
                    "/api/state",
                    headers={"X-Patrol-Token": token, "Origin": "https://evil.example"},
                )
                assert st == 403
                st, _, _ = _http_request(
                    url,
                    "GET",
                    "/api/state",
                    headers={"X-Patrol-Token": token, "Sec-Fetch-Site": "cross-site"},
                )
                assert st == 403
                st, _, _ = _http_request(
                    url,
                    "POST",
                    "/api/save",
                    headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
                    body=b" " * (editor._MAX_BODY_BYTES + 1),
                )
                assert st == 413

                # Valid HTML and state loads.
                st, hdrs, body = _http_request(url, "GET", f"/?token={token}")
                assert st == 200 and b"<!doctype html>" in body.lower()
                assert "default-src 'none'" in hdrs.get("Content-Security-Policy", "")
                st, _, state_raw = _http_request(url, "GET", "/api/state", headers={"X-Patrol-Token": token})
                assert st == 200
                state = json.loads(state_raw.decode("utf-8"))
                assert state["player"] == {"x": 50.5, "y": 86.5}
                assert state["initial_bounds"] is None

                # Out-of-range save is rejected cleanly with 400 and session stays open.
                st, _, bad_raw = _http_request(
                    url,
                    "POST",
                    "/api/save",
                    headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
                    body=json.dumps({"left": 60.0, "right": 90.0, "tolerance": 2.0}).encode("utf-8"),
                )
                assert st == 400 and not json.loads(bad_raw.decode("utf-8"))["ok"]

                # Tampered y is rejected.
                st, _, _ = _http_request(
                    url,
                    "POST",
                    "/api/save",
                    headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
                    body=json.dumps({"left": 30.0, "right": 90.0, "y": 90.5, "tolerance": 2.0}).encode("utf-8"),
                )
                assert st == 400

                # Valid save succeeds and returns saved Bounds.
                st, _, ok_raw = _http_request(
                    url,
                    "POST",
                    "/api/save",
                    headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
                    body=json.dumps({"left": 30.0, "right": 90.0, "tolerance": 2.5}).encode("utf-8"),
                )
                assert st == 200
                payload = json.loads(ok_raw.decode("utf-8"))
                assert payload["ok"] is True
                assert payload["bounds"] == {"left": 30.0, "right": 90.0, "y": 86.5, "tolerance": 2.5}
            except BaseException as exc:  # pragma: no cover - surfaced below
                client_errors.append(exc)

        threading.Thread(target=drive, daemon=True).start()
        return True

    monkeypatch.setattr(editor.webbrowser, "open", fake_open)
    result = editor.edit_bounds(PROFILE, CHAR_A, sample, cfg)
    assert not client_errors, f"Client assertions failed: {client_errors}"
    assert len(opened_urls) == 1
    assert result == Bounds(left=30.0, right=90.0, y=86.5, tolerance=2.5)
    assert load_bounds(PROFILE, CHAR_A, sample, cfg) == result


def test_saved_bounds_survive_late_cancel(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample, cfg = _synthetic_sample(), _settings()
    session = editor.PatrolBoundsEditorSession(PROFILE, CHAR_A, sample, cfg)
    saved = Bounds(30.0, 90.0, 86.5, 2.0)
    # The status is committed under lock before the browser response completes.
    assert session._finish("saved", saved, signal=False)
    assert session.wait(cancelled=lambda: "paused") == saved


@pytest.mark.parametrize("endpoint", ["/api/cancel", "/api/close"])
def test_editor_cancel_and_close_exit_without_saving(monkeypatch, tmp_path, endpoint):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample = _synthetic_sample(xy=(50.5, 86.5))
    cfg = _settings(editor_timeout_sec=5.0)
    errors: list[BaseException] = []

    def fake_open(url: str, new: int = 0) -> bool:
        token = _extract_token(url)

        def drive() -> None:
            try:
                st, _, _ = _http_request(
                    url,
                    "POST",
                    endpoint,
                    headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
                    body=b"{}",
                )
                assert st == 200
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threading.Thread(target=drive, daemon=True).start()
        return True

    monkeypatch.setattr(editor.webbrowser, "open", fake_open)
    with pytest.raises(editor.EditorCancelled):
        editor.edit_bounds(PROFILE, CHAR_A, sample, cfg)
    assert not errors
    assert load_bounds(PROFILE, CHAR_A, sample, cfg) is None


def test_editor_timeout_exits_without_saving(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample = _synthetic_sample(xy=(50.5, 86.5))
    cfg = _settings(editor_timeout_sec=0.15)
    monkeypatch.setattr(editor.webbrowser, "open", lambda *a, **kw: True)
    with pytest.raises(TimeoutError):
        editor.edit_bounds(PROFILE, CHAR_A, sample, cfg)
    assert load_bounds(PROFILE, CHAR_A, sample, cfg) is None


def test_editor_grace_close_recovers_on_reload(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample = _synthetic_sample(xy=(50.5, 86.5))
    cfg = _settings(editor_timeout_sec=3.0)
    with editor.PatrolBoundsEditorSession(PROFILE, CHAR_A, sample, cfg, close_grace_sec=0.4) as session:
        token = session.token
        st, _, _ = _http_request(
            session.url,
            "POST",
            "/api/close",
            headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
            body=json.dumps({"grace": True}).encode("utf-8"),
        )
        assert st == 200
        # Re-requesting state cancels the pending close timer.
        st, _, _ = _http_request(session.url, "GET", "/api/state", headers={"X-Patrol-Token": token})
        assert st == 200
        st, _, _ = _http_request(
            session.url,
            "POST",
            "/api/save",
            headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
            body=json.dumps({"left": 40.0, "right": 70.0, "tolerance": 2.0}).encode("utf-8"),
        )
        assert st == 200
        assert session.wait() == Bounds(left=40.0, right=70.0, y=86.5, tolerance=2.0)


def test_editor_updates_unique_range_and_preserves_separate_platform(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings()
    a, b = _synthetic_sample(xy=(30, 86)), _synthetic_sample(xy=(90, 86))
    moved = _synthetic_sample(xy=(32, 87))
    for sample, interval in [(a, Bounds(15, 60, 86, 2)), (b, Bounds(72, 100, 86, 2)),
                             (moved, Bounds(20, 58, 87, 1))]:
        save_bounds(PROFILE, CHAR_A, sample, interval, cfg, replace_current=True)
    assert load_bounds(PROFILE, CHAR_A, a, cfg) == Bounds(20, 58, 87, 1)
    assert load_bounds(PROFILE, CHAR_A, b, cfg) == Bounds(72, 100, 86, 2)
