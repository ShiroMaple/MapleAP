"""Offline tests for dual outer/inner patrol bounds, height bands, and editor."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from src.decision import patrol_bounds as pb
from src.decision.patrol_bounds import (
    Bounds,
    MiniSample,
    load_bounds,
    resolve_bounds,
    save_bounds,
    validate_bounds,
)
from tools import patrol_bounds_editor as editor

PROFILE = "mscw_classic"
CHAR_A = "assassin_main"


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
        "patrol_inset_px": 200,
        "idle_width_px": 400,
        "max_height_tolerance_px": 20,
    }
    base.update(overrides)
    return base


def _sample(
    *,
    width: int = 160,
    height: int = 200,
    xy: tuple[float, float] = (50.0, 86.0),
    sig_cols: slice = slice(0, 12),
) -> MiniSample:
    crop = np.full((height, width, 3), 24, dtype=np.uint8)
    sig = np.zeros((34, 103), dtype=np.float32)
    sig[:, sig_cols] = 100.0
    return MiniSample(crop=crop, xy=xy, signature=sig)


def _http(
    url: str,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname or "127.0.0.1", parts.port, timeout=5.0)
    try:
        conn.putrequest(method, path)
        req_headers = dict(headers or {})
        if body is not None:
            req_headers.setdefault("Content-Length", str(len(body)))
        for k, v in req_headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _token(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


def test_resolve_bounds_inset_rules_and_defaults():
    # Wide platform (80 mm = 1280 game px > 400): inset 200/16 = 12.5 each side.
    wide = resolve_bounds(Bounds(20, 100, 80, 2), _settings())
    assert wide == Bounds(20.0, 100.0, 80.0, 2.0, 32.5, 87.5, 5.0)

    # >400 game px (36 mm = 576 game px): prefers 12.5 over width/4 (9.0).
    mid = resolve_bounds(Bounds(20, 56, 80, 1.5), _settings())
    assert mid.patrol_left == pytest.approx(32.5)
    assert mid.patrol_right == pytest.approx(43.5)
    assert mid.tolerance == pytest.approx(1.5)
    assert mid.height_tolerance == pytest.approx(5.0)

    # Just over 400 game px (25.5 mm = 408 game px): inset 12.5 clamped to preserve inner >= 4.
    just_over = resolve_bounds(Bounds(20, 45.5, 80, 2), _settings())
    assert just_over.left < just_over.patrol_left < just_over.patrol_right < just_over.right
    assert just_over.patrol_right - just_over.patrol_left == pytest.approx(4.0)

    # Exactly 400 game px (25 mm): not >400, uses min(12.5, 25/4) = 6.25.
    exact_400 = resolve_bounds(Bounds(20, 45, 80, 2), _settings())
    assert exact_400.patrol_left == pytest.approx(26.25)
    assert exact_400.patrol_right == pytest.approx(38.75)

    # Narrow platform (20 mm = 320 game px <= 400): width/4 = 5.0 each side.
    narrow = resolve_bounds(Bounds(20, 40, 80, 2), _settings())
    assert narrow.patrol_left == pytest.approx(25.0)
    assert narrow.patrol_right == pytest.approx(35.0)

    # Very narrow platform (6 mm) with default turn_margin_px=1.5 -> inner width 4.0 > 3.0.
    tiny = resolve_bounds(Bounds(20, 26, 80, 2), _settings(turn_margin_px=1.5))
    assert tiny.left < tiny.patrol_left < tiny.patrol_right < tiny.right
    assert tiny.patrol_right - tiny.patrol_left == pytest.approx(4.0)
    assert tiny.patrol_right - tiny.patrol_left > 2 * 1.5

    # Larger turn_margin_px=2.5 on width=6 -> inner width strictly > 5.0 and strictly nested.
    tiny_big_turn = resolve_bounds(Bounds(20, 26, 80, 2), _settings(turn_margin_px=2.5))
    assert tiny_big_turn.left < tiny_big_turn.patrol_left < tiny_big_turn.patrol_right < tiny_big_turn.right
    assert tiny_big_turn.patrol_right - tiny_big_turn.patrol_left > 5.0

    # Custom scale and height_tolerance override stay independent from horizontal tolerance.
    custom = resolve_bounds(
        Bounds(10, 90, 50, 1.0, height_tolerance=9.0),
        _settings(pixels_per_minimap_px=8.0, patrol_inset_px=160.0, idle_width_px=320.0),
    )
    assert custom.patrol_left == pytest.approx(30.0)
    assert custom.patrol_right == pytest.approx(70.0)
    assert custom.tolerance == pytest.approx(1.0)
    assert custom.height_tolerance == pytest.approx(9.0)

    # Explicit inner bounds are preserved unchanged.
    explicit = resolve_bounds(Bounds(10, 90, 50, 2.0, 22.0, 77.0, 7.5), _settings())
    assert explicit == Bounds(10.0, 90.0, 50.0, 2.0, 22.0, 77.0, 7.5)


def test_resolve_and_validate_bounds_edge_cases():
    cfg = _settings()
    with pytest.raises(ValueError):
        resolve_bounds(Bounds(20, 24, 80, 2), cfg)  # width 4.0 cannot strictly nest >= 4.0
    with pytest.raises(ValueError):
        resolve_bounds(Bounds(20, 80, 80, 2, patrol_left=30), cfg)
    with pytest.raises(ValueError):
        resolve_bounds(Bounds(20, 80, 80, 2, 20, 70), cfg)  # not strictly nested
    with pytest.raises(ValueError):
        resolve_bounds(Bounds(20, 80, 80, 2, height_tolerance=21), cfg)

    # Player start in outer buffer zone (outside inner patrol bounds) is valid.
    s_buf = _sample(xy=(22.0, 86.0))
    valid_buf = Bounds(20.0, 100.0, 86.0, 0.5, 35.0, 85.0, 12.0)
    validate_bounds(s_buf, valid_buf, cfg)

    # Custom height_tolerance governs Y check, distinct from horizontal tolerance.
    validate_bounds(_sample(xy=(50.0, 94.0)), valid_buf, cfg)
    with pytest.raises(ValueError):
        validate_bounds(_sample(xy=(50.0, 99.0)), valid_buf, cfg)

    invalid = [
        Bounds(20, 100, 86, 2, patrol_left=35),
        Bounds(20, 100, 86, 2, 20, 85, 5),
        Bounds(20, 100, 86, 2, 35, 100, 5),
        Bounds(20, 100, 86, 2, 50, 53.5, 5),  # inner width 3.5 < 4.0
        Bounds(20, 100, 86, 2, 35, 85, -0.5),
        Bounds(20, 100, 86, 2, 35, 85, 20.5),
    ]
    for bad in invalid:
        with pytest.raises(ValueError):
            validate_bounds(_sample(xy=(50.0, 86.0)), bad, cfg)

    # Larger turn_margin_px rejects inner width == 2 * turn_margin_px.
    with pytest.raises(ValueError):
        validate_bounds(_sample(xy=(50.0, 86.0)), Bounds(20, 100, 86, 2, 48, 52, 5), _settings(turn_margin_px=2.0))


def test_old_file_compat_and_new_fields_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings()
    s = _sample(xy=(50.0, 86.0))

    # Write a legacy 4-field bounds file and confirm it loads with None optional fields.
    legacy = Bounds(20.0, 100.0, 86.0, 2.0)
    legacy_path = save_bounds(PROFILE, CHAR_A, s, legacy, cfg)
    raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert set(raw["bounds"].keys()) == {"left", "right", "y", "tolerance"}
    loaded_legacy = load_bounds(PROFILE, CHAR_A, s, cfg)
    assert loaded_legacy == legacy
    resolved = resolve_bounds(loaded_legacy, cfg)
    assert resolved.patrol_left == pytest.approx(32.5)
    assert resolved.patrol_right == pytest.approx(87.5)
    assert resolved.height_tolerance == pytest.approx(5.0)

    # Save full dual bounds with distinct tolerance and height_tolerance.
    full = Bounds(20.0, 100.0, 86.0, 1.5, 34.0, 82.0, 8.0)
    saved_path = save_bounds(PROFILE, CHAR_A, s, full, cfg, replace_current=True)
    raw_full = json.loads(saved_path.read_text(encoding="utf-8"))
    assert raw_full["bounds"] == {
        "left": 20.0,
        "right": 100.0,
        "y": 86.0,
        "tolerance": 1.5,
        "patrol_left": 34.0,
        "patrol_right": 82.0,
        "height_tolerance": 8.0,
    }
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(22.0, 93.0)), cfg) == full
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(22.0, 95.0)), cfg) is None

    # Half-specified inner bounds in disk file are treated as corrupted and ignored.
    corrupted = dict(raw_full)
    corrupted["bounds"] = dict(raw_full["bounds"])
    corrupted["bounds"].pop("patrol_right")
    saved_path.write_text(json.dumps(corrupted), encoding="utf-8")
    assert load_bounds(PROFILE, CHAR_A, s, cfg) is None


def test_overlapping_layers_pick_nearest_unique_without_overwriting(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings()

    layer_a = Bounds(10.0, 100.0, 80.0, 2.0, 22.5, 87.5, 10.0)
    layer_b = Bounds(10.0, 100.0, 86.0, 1.0, 25.0, 80.0, 6.0)
    path_a = save_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 80.0)), layer_a, cfg, replace_current=True)
    path_b = save_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 86.0)), layer_b, cfg, replace_current=True)

    # Saving layer B inside layer A's wide height band must NOT overwrite layer A.
    assert path_a != path_b and path_a.is_file() and path_b.is_file()
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 80.0)), cfg) == layer_a
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 85.0)), cfg) == layer_b
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 81.5)), cfg) == layer_a
    # Equidistant midpoint (dy=3.0 to both) is ambiguous -> None.
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 83.0)), cfg) is None

    # Adding an overlapping legacy layer at y=90 still resolves nearest unique when custom layer overlaps.
    layer_c = Bounds(10.0, 100.0, 90.0, 2.0)
    path_c = save_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 90.0)), layer_c, cfg, replace_current=True)
    assert path_c not in (path_a, path_b)
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 90.0)), cfg) == layer_c
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 86.0)), cfg) == layer_b


def test_editor_html_contract_and_dual_save_flow(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings(editor_timeout_sec=5.0)

    html = Path(editor._HTML_PATH).read_text(encoding="utf-8")
    assert not re.search(r"https?://", html)
    css_fonts = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)px", html)]
    canvas_fonts = [float(v) for v in re.findall(r"ctx\.font\s*=\s*\"[^\"]*?([0-9.]+)px", html)]
    assert css_fonts and min(css_fonts) >= 12.0
    assert canvas_fonts and min(canvas_fonts) >= 12.0
    for marker in ("inputPatrolLeft", "inputPatrolRight", "restoreDefaultBtn", "inputHeightTol", "inputTol"):
        assert marker in html

    # Existing wide-band layer at y=80; open editor at y=86 (inside layer A's band) and save layer B.
    layer_a = Bounds(10.0, 100.0, 80.0, 2.0, 22.5, 87.5, 10.0)
    save_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 80.0)), layer_a, cfg)

    # Place player inside outer bounds [15, 95] but outside inner bounds [32, 80].
    sample_b = _sample(xy=(20.0, 86.0))
    errors: list[BaseException] = []

    def fake_open(url: str, new: int = 0) -> bool:
        tok = _token(url)
        hdrs = {"X-Patrol-Token": tok, "Content-Type": "application/json"}

        def drive() -> None:
            try:
                st, raw = _http(url, "GET", "/api/state", headers={"X-Patrol-Token": tok})
                assert st == 200
                state = json.loads(raw.decode("utf-8"))
                assert state["settings"]["patrol_inset_px"] == 200.0
                assert state["settings"]["idle_width_px"] == 400.0
                assert state["settings"]["max_height_tolerance_px"] == 20.0

                bad_payloads = [
                    {"left": 15, "right": 95, "patrol_left": 32, "tolerance": 2, "height_tolerance": 4},
                    {"left": 15, "right": 95, "patrol_left": 15, "patrol_right": 80, "tolerance": 2, "height_tolerance": 4},
                    {"left": 15, "right": 95, "patrol_left": 40, "patrol_right": 43, "tolerance": 2, "height_tolerance": 4},
                    {"left": 15, "right": 95, "patrol_left": 32, "patrol_right": 80, "tolerance": 2, "height_tolerance": 25},
                ]
                for bad in bad_payloads:
                    st, _ = _http(url, "POST", "/api/save", headers=hdrs, body=json.dumps(bad).encode("utf-8"))
                    assert st == 400

                ok = {
                    "left": 15.0,
                    "right": 95.0,
                    "patrol_left": 32.0,
                    "patrol_right": 80.0,
                    "tolerance": 1.5,
                    "height_tolerance": 4.0,
                }
                st, ok_raw = _http(url, "POST", "/api/save", headers=hdrs, body=json.dumps(ok).encode("utf-8"))
                assert st == 200
                payload = json.loads(ok_raw.decode("utf-8"))
                assert payload["bounds"] == dict(ok, y=86.0)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threading.Thread(target=drive, daemon=True).start()
        return True

    monkeypatch.setattr(editor.webbrowser, "open", fake_open)
    saved = editor.edit_bounds(PROFILE, CHAR_A, sample_b, cfg)
    assert not errors, errors
    assert saved == Bounds(15.0, 95.0, 86.0, 1.5, 32.0, 80.0, 4.0)
    # Layer A must remain intact and uniquely match at y=80; layer B matches at y=86.
    assert load_bounds(PROFILE, CHAR_A, _sample(xy=(50.0, 80.0)), cfg) == layer_a
    assert load_bounds(PROFILE, CHAR_A, sample_b, cfg) == saved


def test_editor_legacy_initial_bounds_omits_optional_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    cfg = _settings(editor_timeout_sec=5.0)
    sample = _sample(xy=(50.0, 86.0))
    save_bounds(PROFILE, CHAR_A, sample, Bounds(20.0, 100.0, 86.0, 2.0), cfg)

    with editor.PatrolBoundsEditorSession(PROFILE, CHAR_A, sample, cfg) as session:
        st, raw = _http(
            session.url,
            "GET",
            "/api/state",
            headers={"X-Patrol-Token": session.token},
        )
        assert st == 200
        state = json.loads(raw.decode("utf-8"))
        assert state["initial_bounds"] == {"left": 20.0, "right": 100.0, "y": 86.0, "tolerance": 2.0}
