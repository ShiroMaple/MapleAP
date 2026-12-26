"""Offline tests for classic_cn yellow-dot single-platform patrol and editor integration."""

from __future__ import annotations

import copy
import http.client
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import pytest

from src.core.config import ConfigManager
from src.decision import patrol_bounds as pb
from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import Bounds, MiniSample, load_bounds, save_bounds, validate_bounds
from src.vision import stat_checker
from tools import patrol_bounds_editor as editor

VALID_ACTIONS = {"left", "right", "wait", "stop"}
CHAR_ID = "cn_test_char"


def _profile() -> dict:
    return ConfigManager().profile_data("classic_cn")


def _make_cn_client(
    profile: dict,
    *,
    marker_xy: tuple[int, int] = (72, 60),
    hp_ratio: float = 0.75,
    mp_ratio: float = 0.50,
    title_variant: int = 0,
    canvas_size: tuple[int, int] | None = None,
    with_marker: bool = True,
    second_marker_xy: tuple[int, int] | None = None,
    with_title: bool = True,
    with_bars_border: bool = True,
) -> np.ndarray:
    cw, ch = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    frame = np.full((ch, cw, 3), 24, dtype=np.uint8)
    mm = profile["vision"]["minimap"]

    # Minimap title box (distinct ink patterns per title_variant).
    tx, ty, tw, th = mm["map_title"]["box"]
    frame[ty : ty + th, tx : tx + tw] = (190, 178, 160)
    if with_title:
        if title_variant == 0:
            cv2.rectangle(frame, (tx + 8, ty + 6), (tx + 46, ty + 14), (255, 255, 255), -1)
            cv2.rectangle(frame, (tx + 8, ty + 20), (tx + 60, ty + 28), (255, 255, 255), -1)
        else:
            cv2.rectangle(frame, (tx + 48, ty + 6), (tx + 92, ty + 15), (255, 255, 255), -1)
            cv2.rectangle(frame, (tx + 30, ty + 22), (tx + 84, ty + 30), (255, 255, 255), -1)

    # Bordered minimap canvas.
    mx, my, mw, mh = mm["manual_bounds"]
    if canvas_size is not None:
        mw, mh = canvas_size
    frame[my - 1 : my + mh + 1, mx - 1 : mx + mw + 1] = (255, 255, 255)
    frame[my : my + mh, mx : mx + mw] = (42, 46, 52)
    if with_marker:
        px, py = marker_xy
        frame[my + py - 2 : my + py + 2, mx + px - 2 : mx + px + 2] = (0, 255, 255)
    if second_marker_xy is not None:
        sx, sy = second_marker_xy
        frame[my + sy - 2 : my + sy + 2, mx + sx - 2 : mx + sx + 2] = (0, 255, 255)

    # Bottom HP/MP bars with optional crisp white+dark border.
    bars = profile["vision"]["health_bar"]
    for key, ratio, bgr in (
        ("hp_box_px", hp_ratio, (10, 15, 235)),
        ("mp_box_px", mp_ratio, (240, 135, 0)),
    ):
        bx, by, bw, bh = bars[key]
        if with_bars_border:
            frame[by - 2 : by + bh + 2, bx - 2 : bx + bw + 2] = (0, 0, 0)
            frame[by - 1 : by + bh + 1, bx - 1 : bx + bw + 1] = (255, 255, 255)
        frame[by : by + bh, bx : bx + bw] = (183, 183, 183)
        fill = int(round(bw * ratio))
        if fill > 0:
            frame[by : by + bh, bx : bx + fill] = bgr
    return frame


def _sample(
    xy: tuple[float, float],
    *,
    width: int = 144,
    height: int = 118,
    variant: int = 0,
) -> MiniSample:
    crop = np.full((height, width, 3), 42, dtype=np.uint8)
    sig = np.zeros((38, 105), dtype=np.float32)
    if variant == 0:
        sig[6:15, 8:46] = 100.0
        sig[20:29, 8:60] = 100.0
    else:
        sig[6:15, 48:92] = 100.0
        sig[22:31, 30:84] = 100.0
    return MiniSample(crop=crop, xy=xy, signature=sig)


def _http_request(
    url: str,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port
    assert port is not None
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", f"{host}:{port}")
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


def _extract_token(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


def test_profile_isolation_and_options_contract():
    profile = _profile()
    mscw = ConfigManager().profile_data("mscw")
    assert "classic_patrol" in profile
    assert "classic_patrol" not in mscw

    route = ClassicRoute(profile)
    opts = route.options
    opts["min_width_px"] = 999.0
    assert route.options["min_width_px"] == pytest.approx(6.0)

    payload = editor._build_editor_settings_payload(route.options)
    for key in (
        "start_y_tolerance_px",
        "default_tolerance_px",
        "min_width_px",
        "max_tolerance_px",
        "editor_timeout_sec",
        "turn_margin_px",
        "same_layer_y_px",
        "pixels_per_minimap_px",
        "patrol_inset_px",
        "idle_width_px",
        "max_height_tolerance_px",
    ):
        assert key in payload

    bad = copy.deepcopy(profile)
    bad["classic_patrol"]["header_max_diff"] = 100.0
    with pytest.raises(ValueError, match="header_max_diff"):
        ClassicRoute(bad)


def test_real_cn_screenshot_read_vitals_and_bounds_pipeline(monkeypatch, tmp_path):
    cn_path = os.environ.get("CN", "")
    if not cn_path or not Path(cn_path).is_file():
        pytest.skip("CN screenshot path not provided")
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(stat_checker, "_get_ocr_engine", lambda: pytest.fail("OCR must not be called"))

    profile = _profile()
    route = ClassicRoute(profile)
    full = cv2.imread(cn_path, cv2.IMREAD_COLOR)
    assert full is not None and full.shape == (800, 1368, 3)

    ox, oy = profile["vision"]["player_identity"]["client_offset"]
    cw, ch = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    client = full[oy : oy + ch, ox : ox + cw]

    sample = route.read(full)
    sample_client = route.read(client)
    assert sample is not None and sample_client is not None
    assert sample.crop.shape == (118, 144, 3)
    assert sample.xy == sample_client.xy
    assert 0.0 <= sample.xy[0] < sample.crop.shape[1]
    assert 0.0 <= sample.xy[1] < sample.crop.shape[0]
    assert abs(sample.xy[0] - 102.0) <= 1.0
    assert abs(sample.xy[1] - 80.0) <= 1.0
    assert sample.signature.shape == (38, 105)
    assert int(np.count_nonzero(sample.signature)) > 0
    assert route.same_map(sample, sample_client)

    hp, mp = route.vitals(full)
    assert hp is not None and mp is not None
    assert hp == pytest.approx(98.2, abs=1.0)
    assert mp == pytest.approx(100.0, abs=0.5)
    assert route.vitals(client) == (hp, mp)

    bounds = Bounds(
        left=60.0,
        right=130.0,
        y=sample.xy[1],
        tolerance=2.0,
        patrol_left=72.0,
        patrol_right=118.0,
        height_tolerance=2.5,
    )
    validate_bounds(sample, bounds, route.options)
    assert load_bounds("classic_cn", CHAR_ID, sample, route.options) is None
    saved = save_bounds("classic_cn", CHAR_ID, sample, bounds, route.options)
    assert saved.is_file()

    loaded = load_bounds("classic_cn", CHAR_ID, sample, route.options)
    assert loaded == bounds

    with editor.PatrolBoundsEditorSession("classic_cn", CHAR_ID, sample, route.options) as session:
        token = _extract_token(session.url)
        status, body = _http_request(session.url, "GET", "/api/state", headers={"X-Patrol-Token": token})
        assert status == 200
        state = json.loads(body.decode("utf-8"))
        assert state["profile"] == "classic_cn"
        assert state["width"] == 144 and state["height"] == 118
        assert state["player"] == {"x": sample.xy[0], "y": sample.xy[1]}
        assert state["initial_bounds"]["patrol_left"] == 72.0

        save_body = json.dumps(
            {
                "left": 55.0,
                "right": 132.0,
                "y": sample.xy[1],
                "tolerance": 2.0,
                "patrol_left": 70.0,
                "patrol_right": 120.0,
                "height_tolerance": 2.5,
            }
        ).encode("utf-8")
        save_status, save_resp = _http_request(
            session.url,
            "POST",
            "/api/save",
            headers={"X-Patrol-Token": token, "Content-Type": "application/json"},
            body=save_body,
        )
        assert save_status == 200
        assert json.loads(save_resp.decode("utf-8"))["ok"] is True
        edited = session.wait(timeout=2.0)

    assert edited.left == 55.0 and edited.right == 132.0
    assert edited.patrol_left == 70.0 and edited.patrol_right == 120.0
    assert load_bounds("classic_cn", CHAR_ID, sample, route.options) == edited


def test_read_and_vitals_edge_cases(monkeypatch):
    monkeypatch.setattr(stat_checker, "_get_ocr_engine", lambda: pytest.fail("OCR must not be called"))
    profile = _profile()
    route = ClassicRoute(profile)

    frame = _make_cn_client(profile, marker_xy=(64, 52), hp_ratio=0.0, mp_ratio=0.60, title_variant=0)
    sample = route.read(frame)
    assert sample is not None
    assert sample.crop.shape == (118, 144, 3)
    assert sample.xy == pytest.approx((64.0, 52.0), abs=1.0)
    assert int(np.count_nonzero(sample.signature)) > 0
    assert route.vitals(frame) == (0.0, pytest.approx(60.0, abs=1.0))

    # Missing marker, ambiguous dual marker, blank title, and wrong size must yield None.
    assert route.read(_make_cn_client(profile, with_marker=False)) is None
    assert route.read(_make_cn_client(profile, marker_xy=(40, 50), second_marker_xy=(90, 50))) is None
    assert route.read(_make_cn_client(profile, with_title=False)) is None
    assert route.read(np.zeros((720, 1280, 3), dtype=np.uint8)) is None
    assert route.read(None) is None

    # Broken bar border yields (None, None) rather than guessing.
    assert route.vitals(_make_cn_client(profile, with_bars_border=False)) == (None, None)
    assert route.vitals(None) == (None, None)

    # Different title or different minimap canvas size must fail same_map.
    other_title = route.read(_make_cn_client(profile, marker_xy=(64, 52), title_variant=1))
    other_size = route.read(_make_cn_client(profile, marker_xy=(64, 52), canvas_size=(120, 96)))
    assert other_title is not None and other_size is not None
    assert not route.same_map(sample, other_title)
    assert not route.same_map(sample, other_size)


def test_patrol_bounce_outer_band_return_and_strict_bounds():
    route = ClassicRoute(_profile())
    bounds = Bounds(
        left=30.0,
        right=110.0,
        y=60.0,
        tolerance=4.0,
        patrol_left=40.0,
        patrol_right=100.0,
        height_tolerance=2.5,
    )

    # Start in left half of inner circle -> patrol right until turn_right (98.5), then bounce left.
    action, reason = route.intent(_sample((60.0, 60.0)), bounds, 0.0)
    assert (action, reason) == ("right", "patrol_right")
    assert route.intent(_sample((85.0, 60.0)), bounds, 0.5) == ("right", "patrol_right")
    assert route.intent(_sample((98.5, 60.0)), bounds, 1.0) == ("left", "turn_left")
    assert route.intent(_sample((70.0, 60.0)), bounds, 1.5) == ("left", "patrol_left")
    assert route.intent(_sample((41.5, 60.0)), bounds, 2.0) == ("right", "turn_right")

    # Between outer and inner bounds: allow returning inward only, never outward.
    route.reset()
    assert route.intent(_sample((35.0, 60.0)), bounds, 3.0) == ("right", "return_inner_right")
    assert route.intent(_sample((45.0, 60.0)), bounds, 3.5) == ("right", "patrol_right")
    assert route.intent(_sample((105.0, 60.0)), bounds, 4.0) == ("left", "return_inner_left")
    assert route.intent(_sample((95.0, 60.0)), bounds, 4.5) == ("left", "patrol_left")

    # Strictly forbid stepping past outer bounds even when tolerance > 0.
    assert route.intent(_sample((29.5, 60.0)), bounds, 5.0) == ("stop", "outside_left")
    assert route.intent(_sample((110.5, 60.0)), bounds, 5.5) == ("stop", "outside_right")

    # Single-ring bounds without explicit inner interval resolve safely via route.options.
    route.reset()
    single = Bounds(left=30.0, right=110.0, y=60.0, tolerance=2.0)
    act, rsn = route.intent(_sample((50.0, 60.0)), single, 6.0)
    assert act in VALID_ACTIONS and act == "right" and rsn == "patrol_right"


def test_map_change_height_missing_marker_and_stuck_detection():
    route = ClassicRoute(_profile())
    bounds = Bounds(
        left=30.0,
        right=110.0,
        y=60.0,
        tolerance=2.0,
        patrol_left=40.0,
        patrol_right=100.0,
        height_tolerance=2.5,
    )

    assert route.intent(_sample((60.0, 60.0)), bounds, 0.0)[0] == "right"
    assert route.intent(None, bounds, 0.5) == ("stop", "marker_missing")
    assert route.intent(_sample((60.0, 63.0)), bounds, 1.0) == ("stop", "height_mismatch")
    assert route.intent(_sample((60.0, 60.0), variant=1), bounds, 1.5) == ("stop", "map_changed")
    assert route.intent(_sample((60.0, 60.0), width=120, height=96), bounds, 2.0) == ("stop", "map_changed")

    # Progress resets stuck timer; stalling >= stuck_timeout_sec latches stop until reset().
    route.reset()
    assert route.intent(_sample((60.0, 60.0)), bounds, 10.0)[0] == "right"
    assert route.intent(_sample((61.0, 60.0)), bounds, 12.0)[0] == "right"
    assert route.intent(_sample((61.5, 60.0)), bounds, 14.5)[0] == "right"
    assert route.intent(_sample((61.5, 60.0)), bounds, 15.1) == ("stop", "stuck")
    assert route.intent(_sample((65.0, 60.0)), bounds, 15.5) == ("stop", "stuck")

    route.reset()
    assert route.intent(_sample((65.0, 60.0)), bounds, 16.0)[0] == "right"

    # Non-monotonic timestamps fail closed.
    assert route.intent(_sample((66.0, 60.0)), bounds, 15.0) == ("stop", "time_went_backwards")
