"""Offline tests for the paired-platform annotation editor and loopback server."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from tools import paired_editor as pe
from tools import patrol_bounds_editor as pbe

_EXPECTED_TOP_KEYS = {"upper", "lower", "rope_x"}
_EXPECTED_LAYER_KEYS = {
    "left",
    "right",
    "y",
    "patrol_left",
    "patrol_right",
    "height_tolerance",
    "tolerance",
}


def _options(**overrides) -> dict:
    base = {
        "pixels_per_minimap_px": 16.0,
        "plate_offset": 24.0,
        "patrol_inset_px": 200.0,
        "same_layer_y_px": 5.0,
        "editor_timeout_sec": 5.0,
        "default_tolerance_px": 2.0,
    }
    base.update(overrides)
    return base


def _frame(width: int = 1280, height: int = 720) -> np.ndarray:
    return np.full((height, width, 3), 32, dtype=np.uint8)


def _sample(width: int = 160, height: int = 180, xy: tuple[float, float] = (60.0, 140.0)) -> SimpleNamespace:
    crop = np.full((height, width, 3), 18, dtype=np.uint8)
    return SimpleNamespace(crop=crop, xy=xy)


def _valid_payload(**overrides) -> dict:
    base = {
        "upper": {
            "left": 20.0,
            "right": 110.0,
            "y": 95.0,
            "patrol_left": 32.5,
            "patrol_right": 97.5,
            "height_tolerance": 5.0,
            "tolerance": 2.0,
        },
        "lower": {
            "left": 15.0,
            "right": 125.0,
            "y": 140.0,
            "patrol_left": 27.5,
            "patrol_right": 112.5,
            "height_tolerance": 5.0,
            "tolerance": 2.0,
        },
        "rope_x": 64.5,
    }
    base.update(overrides)
    return base


def _http(
    url: str,
    method: str,
    path: str,
    *,
    host_override: str | None = None,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname or "127.0.0.1", parts.port, timeout=5.0)
    try:
        conn.putrequest(method, path, skip_host=host_override is not None)
        req_headers = dict(headers or {})
        if host_override is not None:
            conn.putheader("Host", host_override)
        if body is not None:
            req_headers.setdefault("Content-Length", str(len(body)))
        for k, v in req_headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        resp_headers = {k: v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp.read()
    finally:
        conn.close()


def _token(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


def test_html_security_chinese_and_font_floor():
    html = Path(pe._HTML_PATH).read_text(encoding="utf-8")
    assert not re.search(r"https?://", html)
    assert 'lang="zh-CN"' in html

    css_fonts = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)px", html)]
    canvas_fonts = [float(v) for v in re.findall(r'ctx\.font\s*=\s*"[^"]*?([0-9.]+)px', html)]
    assert css_fonts and min(css_fonts) >= 12.0
    assert canvas_fonts and min(canvas_fonts) >= 12.0

    # Confirm coordinate conversion formula matches spec:
    # minimap = player + (screen - (plate.x, plate.y - plate_offset)) / pixels_per_minimap_px
    assert "d.plate.y - d.options.plate_offset" in html
    assert "d.player.x + (sx - anchorX) / scale" in html
    assert "d.player.y + (sy - anchorY) / scale" in html

    # Confirm key interactive elements exist.
    for marker in ("frameCanvas", "minimapCanvas", "upperAutoBtn", "lowerAutoBtn", "ropeX", "saveBtn", "cancelBtn"):
        assert marker in html


def test_screen_to_minimap_formula():
    mx, my = pe.screen_to_minimap(
        sx=800.0,
        sy=340.0,
        player_xy=(60.0, 140.0),
        plate_xy=(640.0, 524.0),
        plate_offset=24.0,
        pixels_per_minimap_px=16.0,
    )
    # anchor = (640, 500); dx = 160 -> +10; dy = -160 -> -10
    assert mx == pytest.approx(70.0)
    assert my == pytest.approx(130.0)


def test_validate_pair_payload_strict_schema_and_geometry():
    valid = _valid_payload()
    norm = pe.validate_pair_payload(valid, 160, 180)
    assert set(norm.keys()) == _EXPECTED_TOP_KEYS
    assert set(norm["upper"].keys()) == _EXPECTED_LAYER_KEYS
    assert set(norm["lower"].keys()) == _EXPECTED_LAYER_KEYS
    assert isinstance(norm["rope_x"], float)

    # Extra top-level or nested keys rejected.
    extra_top = _valid_payload(extra=1)
    with pytest.raises(ValueError):
        pe.validate_pair_payload(extra_top, 160, 180)

    extra_nested = _valid_payload()
    extra_nested["upper"]["foo"] = 1.0
    with pytest.raises(ValueError):
        pe.validate_pair_payload(extra_nested, 160, 180)

    # Missing key rejected.
    missing = _valid_payload()
    missing["lower"].pop("height_tolerance")
    with pytest.raises(ValueError):
        pe.validate_pair_payload(missing, 160, 180)

    # Boolean / non-finite values rejected.
    bad_bool = _valid_payload(rope_x=True)
    with pytest.raises(ValueError):
        pe.validate_pair_payload(bad_bool, 160, 180)

    bad_nan = _valid_payload(rope_x=float("nan"))
    with pytest.raises(ValueError):
        pe.validate_pair_payload(bad_nan, 160, 180)

    # Upper must be strictly above lower (smaller Y).
    inverted = _valid_payload()
    inverted["upper"]["y"] = 140.0
    inverted["lower"]["y"] = 140.0
    with pytest.raises(ValueError):
        pe.validate_pair_payload(inverted, 160, 180)

    # Patrol must be strictly inside outer platform bounds.
    bad_patrol = _valid_payload()
    bad_patrol["upper"]["patrol_left"] = bad_patrol["upper"]["left"]
    with pytest.raises(ValueError):
        pe.validate_pair_payload(bad_patrol, 160, 180)

    # Out-of-minimap bounds rejected.
    oob = _valid_payload(rope_x=161.0)
    with pytest.raises(ValueError):
        pe.validate_pair_payload(oob, 160, 180)


def test_edit_pair_security_callback_error_recovery_and_save(monkeypatch):
    frame = _frame()
    sample = _sample()
    plate = (640.0, 524.0)
    opts = _options(editor_timeout_sec=5.0)
    prev = _valid_payload(rope_x=58.0)

    saved_calls: list[dict] = []
    client_errors: list[BaseException] = []

    def save_cb(payload: dict) -> None:
        saved_calls.append(payload)
        if len(saved_calls) == 1:
            raise ValueError("绳索位置未与下层平台重合")

    def fake_open(url: str, new: int = 0) -> bool:
        tok = _token(url)
        hdrs = {pe._TOKEN_HEADER: tok, "Content-Type": "application/json"}

        def drive() -> None:
            try:
                assert url.startswith("http://127.0.0.1:")
                # Token, Host, Origin, Fetch-Site, body-size guards.
                st, _, _ = _http(url, "GET", "/")
                assert st == 403
                st, _, _ = _http(url, "GET", f"/?token={tok}", host_override="evil.example")
                assert st == 403
                st, _, _ = _http(
                    url,
                    "GET",
                    "/api/state",
                    headers={pe._TOKEN_HEADER: tok, "Origin": "https://evil.example"},
                )
                assert st == 403
                st, _, _ = _http(
                    url,
                    "GET",
                    "/api/state",
                    headers={pe._TOKEN_HEADER: tok, "Sec-Fetch-Site": "cross-site"},
                )
                assert st == 403
                st, _, _ = _http(
                    url,
                    "POST",
                    "/api/save",
                    headers=hdrs,
                    body=b" " * (pbe._MAX_BODY_BYTES + 1),
                )
                assert st == 413

                # Non-finite JSON constant rejected.
                st, _, _ = _http(
                    url,
                    "POST",
                    "/api/save",
                    headers=hdrs,
                    body=b'{"rope_x": NaN}',
                )
                assert st == 400

                # HTML + CSP header.
                st, rh, body = _http(url, "GET", f"/?token={tok}")
                assert st == 200 and b"<!doctype html>" in body.lower()
                assert "default-src 'none'" in rh.get("Content-Security-Policy", "")

                # State reflects inputs and prefilled previous payload.
                st, _, state_raw = _http(url, "GET", "/api/state", headers={pe._TOKEN_HEADER: tok})
                assert st == 200
                state = json.loads(state_raw.decode("utf-8"))
                assert state["frame_width"] == 1280 and state["frame_height"] == 720
                assert state["minimap_width"] == 160 and state["minimap_height"] == 180
                assert state["player"] == {"x": 60.0, "y": 140.0}
                assert state["plate"] == {"x": 640.0, "y": 524.0}
                assert state["previous"] == prev
                assert state["frame_data_url"].startswith("data:image/png;base64,")
                assert state["minimap_data_url"].startswith("data:image/png;base64,")

                # Schema violation rejected without exiting.
                bad = _valid_payload(extra="nope")
                st, _, bad_raw = _http(url, "POST", "/api/save", headers=hdrs, body=json.dumps(bad).encode("utf-8"))
                assert st == 400 and not json.loads(bad_raw.decode("utf-8"))["ok"]

                # First save raises ValueError from callback -> 400 error returned, session stays open.
                first = _valid_payload(rope_x=5.0)
                st, _, err_raw = _http(url, "POST", "/api/save", headers=hdrs, body=json.dumps(first).encode("utf-8"))
                assert st == 400
                err_json = json.loads(err_raw.decode("utf-8"))
                assert err_json["ok"] is False
                assert "绳索位置未与下层平台重合" in err_json["error"]

                # Retry save succeeds and returns exact normalized payload.
                final = _valid_payload(rope_x=66.0)
                st, _, ok_raw = _http(url, "POST", "/api/save", headers=hdrs, body=json.dumps(final).encode("utf-8"))
                assert st == 200
                ok_json = json.loads(ok_raw.decode("utf-8"))
                assert ok_json == {"ok": True, "payload": final}
            except BaseException as exc:  # pragma: no cover
                client_errors.append(exc)

        threading.Thread(target=drive, daemon=True).start()
        return True

    monkeypatch.setattr(pe.webbrowser, "open", fake_open)
    result = pe.edit_pair(frame, sample, plate, opts, prev, save_cb)
    assert not client_errors, client_errors
    assert len(saved_calls) == 2
    assert set(result.keys()) == _EXPECTED_TOP_KEYS
    assert set(result["upper"].keys()) == _EXPECTED_LAYER_KEYS
    assert set(result["lower"].keys()) == _EXPECTED_LAYER_KEYS
    assert result == _valid_payload(rope_x=66.0)


@pytest.mark.parametrize("endpoint", ["/api/cancel", "/api/close"])
def test_edit_pair_cancel_and_close(monkeypatch, endpoint):
    called = False

    def save_cb(_payload: dict) -> None:
        nonlocal called
        called = True

    errors: list[BaseException] = []

    def fake_open(url: str, new: int = 0) -> bool:
        tok = _token(url)
        hdrs = {pe._TOKEN_HEADER: tok, "Content-Type": "application/json"}

        def drive() -> None:
            try:
                st, _, _ = _http(url, "POST", endpoint, headers=hdrs, body=b"{}")
                assert st == 200
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threading.Thread(target=drive, daemon=True).start()
        return True

    monkeypatch.setattr(pe.webbrowser, "open", fake_open)
    with pytest.raises(pbe.EditorCancelled):
        pe.edit_pair(_frame(), _sample(), (640.0, 524.0), _options(), None, save_cb)
    assert not errors
    assert not called


def test_edit_pair_timeout_and_grace_close(monkeypatch):
    monkeypatch.setattr(pe.webbrowser, "open", lambda *a, **kw: True)
    with pytest.raises(TimeoutError):
        pe.edit_pair(_frame(), _sample(), (640.0, 524.0), _options(editor_timeout_sec=0.15), None, lambda _: None)

    with pe.PairedEditorSession(
        _frame(), _sample(), (640.0, 524.0), _options(editor_timeout_sec=3.0), None, lambda _: None, close_grace_sec=0.4
    ) as session:
        hdrs = {pe._TOKEN_HEADER: session.token, "Content-Type": "application/json"}
        st, _, _ = _http(session.url, "POST", "/api/close", headers=hdrs, body=json.dumps({"grace": True}).encode("utf-8"))
        assert st == 200
        # Re-requesting state cancels grace close timer.
        st, _, _ = _http(session.url, "GET", "/api/state", headers={pe._TOKEN_HEADER: session.token})
        assert st == 200
        assert session._status == "pending"


def test_paired_editor_input_validation():
    frame = _frame()
    sample = _sample()
    plate = (640.0, 524.0)
    opts = _options()
    noop = lambda _: None  # noqa: E731

    with pytest.raises(ValueError):
        pe.PairedEditorSession(np.zeros((10, 10), dtype=np.uint8), sample, plate, opts, None, noop)
    with pytest.raises(ValueError):
        pe.PairedEditorSession(frame, SimpleNamespace(crop=sample.crop, xy=(999.0, 10.0)), plate, opts, None, noop)
    with pytest.raises(ValueError):
        pe.PairedEditorSession(frame, sample, (9999.0, 10.0), opts, None, noop)
    with pytest.raises(ValueError):
        pe.PairedEditorSession(frame, sample, plate, {k: v for k, v in opts.items() if k != "plate_offset"}, None, noop)
    with pytest.raises(ValueError):
        pe.PairedEditorSession(frame, sample, plate, opts, None, None)
