"""
Unit tests for Vision Perception module.
"""

import numpy as np
import pytest
from src.vision.health import HealthBarReader
from src.vision.minimap import MinimapTracker
from src.vision.detector import OnnxYoloDetector
from src.vision.rune_solver import RuneSolver


def test_health_bar_reader():
    reader = HealthBarReader()
    # Synthetic frame without valid health bar
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hp, mp, exp = reader.analyze(frame)
    # Defensively retains safe 100.0% when HUD is absent
    assert hp == 100.0
    assert mp == 100.0

    # Draw synthetic adjacent red (HP) and blue (MP) bars in bottom 14%
    frame[700:712, 400:500] = (0, 0, 240)    # Red HP bar (BGR)
    frame[700:712, 502:602] = (240, 0, 0)    # Blue MP bar (BGR)
    hp2, mp2, _ = reader.analyze(frame)
    assert hp2 > 90.0
    assert mp2 > 90.0


def test_minimap_tracker_manual_fallback():
    from src.core.context import AppContext

    # Explicitly test a profile that allows manual fallback. The following
    # test covers the opposite policy for MSCW, where templates are required.
    bounds = [17, 23, 192, 130]
    settings = {
        "vision.minimap.manual_bounds": bounds,
        "vision.minimap.require_profile_templates": False,
        "vision.minimap.auto_detect": True,
    }
    tracker = MinimapTracker(profile_config=settings, runtime_context=AppContext())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rect = tracker.locate_minimap(frame)
    assert rect == tuple(bounds)


def test_mscw_classic_requires_its_calibrated_minimap_chrome_and_marker(monkeypatch):
    import src.vision.minimap as minimap_module
    from src.core.context import AppContext

    settings = {
        "vision.templates_dir": "assets/templates/profiles/mscw_classic",
        "vision.minimap.require_profile_templates": True,
        "vision.minimap.player_template_min_similarity": 0.86,
    }
    monkeypatch.setattr(minimap_module.config, "get", lambda key, default=None: settings.get(key, default))
    context = AppContext()
    monkeypatch.setattr(minimap_module, "context", context)
    tracker = MinimapTracker()
    assert tracker.rune_template is None
    assert tracker.other_template is None

    frame = np.zeros((340, 520, 3), dtype=np.uint8)
    frame[37:55, 10:52] = tracker.tl_template
    frame[212:223, 184:204] = tracker.br_template
    frame[169:178, 125:134] = tracker.player_template
    assert tracker.locate_minimap(frame) == (10, 37, 194, 186)
    assert tracker._track_player(frame[37:223, 10:204]) == (119.5, 136.5)
    frame[169:178, 125:134] = 0
    frame[169:175, 125:131] = (0, 255, 255)
    assert tracker._track_player(frame[37:223, 10:204]) is None

    context.set_minimap_map_state("previous-map", [], False, "scanned")
    frame[212:223, 184:204] = 0
    assert tracker.update(frame) == (None, [])
    assert context.minimap_rect is None
    assert not context.minimap_map_id


def test_mscw_classic_map_identity_is_stable_across_real_capture_sources(monkeypatch, tmp_path):
    from pathlib import Path
    import cv2
    import src.vision.minimap as minimap_module
    from src.core.config import config
    from src.core.context import AppContext

    monkeypatch.setattr(config, "user_path", str(tmp_path / "user.yaml"))
    old_profile = config.get("active_profile")
    assert config.switch_profile("mscw_classic")
    config.set("vision.minimap.map_cache_dir", str(tmp_path / "maps"))
    context = AppContext()
    monkeypatch.setattr(minimap_module, "context", context)
    fixture_dir = Path(__file__).with_name("fixtures") / "minimap"
    tracker = MinimapTracker()
    screenshot = cv2.imread(str(fixture_dir / "mscw_classic_window_screenshot.png"))
    native = cv2.imread(str(fixture_dir / "mscw_classic_screen_capture_kit.png"))
    right_edge = cv2.imread(str(fixture_dir / "mscw_classic_right_portal.png"))
    sunset_sky = cv2.imread(str(fixture_dir / "mscw_classic_sunset_sky.png"))
    sunset_left_edge = cv2.imread(str(fixture_dir / "mscw_classic_sunset_sky_left_edge.png"))
    sunset_right_edge = cv2.imread(str(fixture_dir / "mscw_classic_sunset_sky_right_edge.png"))
    bounds = tracker._detect_content_bounds(screenshot)
    try:
        assert tracker._track_player(right_edge) == (177.5, 154.5)
        covered_marker = right_edge.copy()
        covered_marker[150:159, 173:182] = 0
        assert tracker._track_player(covered_marker) is None

        for crop in (screenshot, native, right_edge, screenshot, native):
            tracker._update_map_topology_state(crop, bounds, player_pos=tracker._track_player(crop))
        active = context.minimap_map_id
        assert active
        assert tracker._map_scan_count == 1

        restarted = MinimapTracker()
        restarted._update_map_topology_state(native, bounds)
        assert restarted._map_scan_count == 0
        assert context.minimap_map_id == active

        # Keep the terrain identical while leaving the title region unreadable.
        blank_title = native.copy()
        x, y, w, h = config.get("vision.minimap.map_title.box")
        blank_title[y:y+h, x:x+w] = 0
        restarted._update_map_topology_state(blank_title, bounds)
        assert not context.minimap_map_id

        # A distinct title must cause settling and then receive a separate identity.
        changed_title = native.copy()
        changed_title[y:y+h, x:x+w] = np.roll(native[y:y+h, x:x+w], 9, axis=1)
        restarted._update_map_topology_state(changed_title, bounds)
        assert context.minimap_scan_status == "settling"
        restarted._update_map_topology_state(changed_title, bounds)
        assert context.minimap_map_id and context.minimap_map_id != active

        # The narrower widget still contains the title, and the taller canvas reaches the floor.
        sunset_pos = tracker._track_player(sunset_sky)
        assert sunset_pos == (23.5, 191.5)
        assert tracker._track_player(sunset_left_edge) == (7.5, 191.5)
        no_marker = sunset_left_edge.copy()
        no_marker[187:196, 5:12] = 0
        assert tracker._track_player(no_marker) is None
        assert tracker._track_player(sunset_right_edge) == (172.5, 183.5)
        no_marker = sunset_right_edge.copy()
        no_marker[179:188, 168:175] = 0
        assert tracker._track_player(no_marker) is None
        sunset_bounds = tracker._detect_content_bounds(sunset_sky, player_pos=sunset_pos)
        assert sunset_bounds == (7, 74, 167, 133)
        restarted._update_map_topology_state(sunset_sky, sunset_bounds, player_pos=sunset_pos)
        assert context.minimap_scan_status == "settling"
        restarted._update_map_topology_state(sunset_sky, sunset_bounds, player_pos=sunset_pos)
        assert context.minimap_map_id == "map_181x223_723f526b"
        assert context.minimap_scan_status == "scanned"

        restarted._update_map_topology_state(native, bounds)
        assert context.minimap_map_id == active
        assert context.minimap_scan_status == "cached"
    finally:
        config.switch_profile(old_profile)


def test_onnx_yolo_detector():
    detector = OnnxYoloDetector()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = detector.detect(frame)
    assert isinstance(boxes, list)


def test_rune_solver_init():
    solver = RuneSolver()
    assert solver is not None
    assert "up" in solver.arrow_templates


def test_health_bar_reader_emits_health_changed_event():
    from src.core.event_bus import HealthChangedEvent, event_bus

    received = []
    event_bus.subscribe(HealthChangedEvent, received.append)
    try:
        reader = HealthBarReader()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[700:712, 400:500] = (0, 0, 240)
        frame[700:712, 502:602] = (240, 0, 0)
        reader.analyze(frame)

        # Drop red HP fill to ~40%
        frame[700:712, 440:500] = (0, 0, 0)
        hp, _, _ = reader.analyze(frame)
        assert hp < 50.0
        assert any(ev.hp < 50.0 for ev in received)
    finally:
        event_bus._subscribers.get(HealthChangedEvent, []).clear()


def test_minimap_content_bounds_and_2d_camera_clamping():
    from src.core.config import config

    config.switch_profile("mscw_modern", persist=False)
    config.set("vision.camera.minimap_content_bounds", None)
    config.set("vision.camera.pixels_per_minimap_px", 16.0)
    config.set("vision.camera.player_screen_y_ratio", 0.54)

    tracker = MinimapTracker()

    # Build realistic minimap crop (280x260): top slate/white UI header + dark playable canvas + white border
    mm = np.full((260, 280, 3), (225, 225, 225), dtype=np.uint8)
    mm[4:98, 6:274] = (190, 175, 155)      # Header chrome
    mm[98:100, 6:274] = (255, 255, 255)    # White header separator
    mm[100, 6:274] = (30, 30, 30)          # 1px dark bevel above canvas
    mm[101:254, 6:274] = (45, 28, 18)      # Playable dark sky/map interior

    bounds = tracker._detect_content_bounds(mm, player_pos=(140.0, 190.0))
    bx, by, bw, bh = bounds
    assert 5 <= bx <= 8
    assert 100 <= by <= 102
    assert 264 <= bw <= 270
    assert 150 <= bh <= 155

    # Middle of map -> near center X (960) & y_ratio (0.54 * 1080 = 583.2)
    mid_sx, mid_sy = tracker.estimate_player_screen_pos(
        1920, 1080, (bx + bw / 2.0, by + bh * 0.5), bounds
    )
    assert abs(mid_sx - 960.0) < 5.0
    assert abs(mid_sy - 583.2) < 5.0

    # Far-left edge -> camera clamps to 0, player screen X moves well left of center
    left_sx, _ = tracker.estimate_player_screen_pos(1920, 1080, (bx + 15.0, by + 40.0), bounds)
    assert left_sx == pytest.approx(240.0, abs=1.0)

    # Far-right edge -> camera clamps to max, player screen X moves right of center
    right_sx, _ = tracker.estimate_player_screen_pos(1920, 1080, (bx + bw - 15.0, by + 40.0), bounds)
    assert right_sx == pytest.approx(1920.0 - 240.0, abs=1.0)

    # Bottom platform -> camera clamps to floor, player screen Y moves below y_ratio
    _, bot_sy = tracker.estimate_player_screen_pos(1920, 1080, (bx + bw / 2.0, by + bh - 12.0), bounds)
    assert bot_sy == pytest.approx(1080.0 - 192.0, abs=1.0)


def test_detector_distance_uses_player_screen_pos():
    from src.core.context import context

    detector = OnnxYoloDetector()
    mob_idx = detector.class_names.index("mob") if "mob" in detector.class_names else 0
    num_channels = 4 + max(len(detector.class_names), mob_idx + 1)
    context.set_player_screen_pos(220.0, 600.0)
    try:
        # Synthetic YOLOv8 output (1, 4+C, 8): 'mob' centered at (320, 600), size (40, 40), conf=0.9
        raw = np.zeros((1, num_channels, max(num_channels + 1, 8)), dtype=np.float32)
        raw[0, 0:4, 0] = [320.0, 600.0, 40.0, 40.0]
        raw[0, 4 + mob_idx, 0] = 0.9
        boxes = detector._postprocess(raw, orig_w=1920, orig_h=1080, scale=1.0, pad=(0, 0))
        assert len(boxes) == 1
        assert boxes[0].distance_to_player == pytest.approx(100.0, abs=1.0)
    finally:
        context.set_player_screen_pos(0.0, 0.0)


def test_minimap_tracker_dynamic_redetect_on_map_change(tmp_path, monkeypatch):
    import cv2
    from src.core.config import config
    from src.vision.minimap import MinimapTracker

    # Exercise the generic synthetic tracker independently of the calibrated game client.
    import copy
    monkeypatch.setattr(config, "_config", copy.deepcopy(config.raw))
    config.set("vision.minimap.require_profile_templates", False)
    config.set("vision.minimap.map_title", None)
    # Build two high-contrast synthetic corner templates
    tl_tpl = np.full((16, 16, 3), 240, dtype=np.uint8)
    tl_tpl[0:4, :] = 30
    tl_tpl[:, 0:4] = 30
    tl_tpl[6:10, 6:10] = [255, 80, 20]

    br_tpl = np.full((16, 16, 3), 235, dtype=np.uint8)
    br_tpl[12:16, :] = 25
    br_tpl[:, 12:16] = 25
    br_tpl[5:10, 5:10] = [40, 190, 255]

    cv2.imwrite(str(tmp_path / "minimap_tl_template.png"), tl_tpl)
    cv2.imwrite(str(tmp_path / "minimap_br_template.png"), br_tpl)

    prev_interval = config.get("vision.minimap.redetect_interval_sec", 0.45)
    prev_auto = config.get("vision.minimap.auto_detect", True)
    prev_tpl_dir = config.get("vision.templates_dir", "assets/templates/profiles/mscw")
    config.set("vision.minimap.auto_detect", True)
    config.set("vision.minimap.redetect_interval_sec", 0.0)
    config.set("vision.templates_dir", str(tmp_path))
    tracker = MinimapTracker()

    try:
        # Frame 1: larger map minimap (12, 14) -> BR bottom-right at (256, 214) -> size (244, 200)
        f1 = np.full((480, 640, 3), 120, dtype=np.uint8)
        f1[14:30, 12:28] = tl_tpl
        f1[198:214, 240:256] = br_tpl
        tracker.update(f1)
        assert tracker.minimap_rect == (12, 14, 244, 200)

        # Transient black loading screen preserves previous rect
        black = np.zeros_like(f1)
        assert tracker.locate_minimap(black, preserve_on_miss=True) == (12, 14, 244, 200)
        assert tracker.minimap_rect == (12, 14, 244, 200)

        # Frame 2 (Map change -> smaller minimap): BR moves inward to (180, 150) -> size (168, 136)
        f2 = np.full((480, 640, 3), 120, dtype=np.uint8)
        f2[14:30, 12:28] = tl_tpl
        f2[134:150, 164:180] = br_tpl
        tracker.update(f2)
        assert tracker.minimap_rect == (12, 14, 168, 136)

        # Frame 3 (Map change -> larger minimap): BR moves outward to (296, 236) -> size (284, 222)
        f3 = np.full((480, 640, 3), 120, dtype=np.uint8)
        f3[14:30, 12:28] = tl_tpl
        f3[220:236, 280:296] = br_tpl
        tracker.update(f3)
        assert tracker.minimap_rect == (12, 14, 284, 222)
    finally:
        config.set("vision.templates_dir", prev_tpl_dir)
        config.set("vision.minimap.redetect_interval_sec", prev_interval)
        config.set("vision.minimap.auto_detect", prev_auto)


def test_detect_mob_hp_ratio():
    from src.core.context import DetectionBox
    from src.vision.health import detect_mob_hp_ratio

    mob = DetectionBox("mob", 0.95, (300, 300, 344, 348), (322, 324), 40.0)

    # 1. Plain background / solid green foliage should return None
    bg = np.full((480, 640, 3), 180, dtype=np.uint8)
    assert detect_mob_hp_ratio(bg, mob) is None
    bg[275:295, 290:360] = (40, 210, 40)
    assert detect_mob_hp_ratio(bg, mob) is None

    # 2. Full green bordered bar -> ratio >= 0.90
    full_bar_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    full_bar_frame[281:286, 299:345] = (15, 15, 15)  # 1px dark outer border
    full_bar_frame[282:285, 300:344] = (30, 230, 30)  # 44px full bright green fill
    r_full = detect_mob_hp_ratio(full_bar_frame, mob)
    assert r_full is not None and r_full >= 0.90

    # 3. Low HP bar (~18% remaining: 8px bright green on left, 36px dark depleted on right)
    low_bar_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    low_bar_frame[281:286, 299:345] = (15, 15, 15)
    low_bar_frame[282:285, 300:308] = (30, 230, 30)
    low_bar_frame[282:285, 308:344] = (20, 20, 20)
    r_low = detect_mob_hp_ratio(low_bar_frame, mob)
    assert r_low is not None and r_low <= 0.25


def test_minimap_bounds_trims_outer_dark_hairline_and_pale_margins():
    tracker = MinimapTracker()
    prev_manual = config_val = None
    from src.core.config import config

    prev_manual = config.get("vision.camera.minimap_content_bounds", None)
    config.set("vision.camera.minimap_content_bounds", None)
    try:
        # Synthetic MSCW-like minimap crop: 1px dark outer outline + pale-blue side margins + header
        mm = np.full((190, 280, 3), 210, dtype=np.uint8)
        mm[0, :] = (32, 32, 32)
        mm[-1, :] = (32, 32, 32)
        mm[:, 0] = (32, 32, 32)
        mm[:, -1] = (32, 32, 32)
        mm[1:45, 1:-1] = (205, 205, 205)      # Title header
        mm[46:188, 1:18] = (218, 195, 178)    # Pale-blue left margin padding
        mm[46:188, 262:279] = (218, 195, 178) # Pale-blue right margin padding
        mm[46:188, 18:262] = (36, 40, 44)     # Inner playable minimap canvas
        mm[120:124, 150:154] = (0, 235, 255)  # Player yellow dot

        cx, cy, cw, ch = tracker._detect_content_bounds(mm, player_pos=(152.0, 122.0))
        assert cx >= 17
        assert cy >= 45
        assert cw <= 246
        assert ch <= 145

        # Plain all-dark synthetic minimap without light chrome must not over-trim
        plain = np.full((120, 160, 3), 28, dtype=np.uint8)
        assert tracker._detect_content_bounds(plain) == (0, 0, 160, 120)
    finally:
        config.set("vision.camera.minimap_content_bounds", prev_manual)


def test_minimap_visual_anchor_compensation_and_map_reset():
    import time
    from src.core.config import config

    tracker = MinimapTracker()
    prev_scale = config.get("vision.camera.pixels_per_minimap_px", 16.0)
    config.set("vision.camera.pixels_per_minimap_px", 10.0)
    try:
        cb = (20, 40, 240, 140)
        ppos = (140.0, 90.0)
        raw_x, raw_y = tracker.estimate_player_screen_pos(1920, 1080, ppos, cb, apply_visual_offset=False)
        tracker.record_visual_anchor(1920, 1080, ppos, (1280.0, 756.0), content_bounds=cb)

        # Pure mode stays deterministic; offset-compensated mode retains calibrated torso screen position
        pure_x, pure_y = tracker.estimate_player_screen_pos(1920, 1080, ppos, cb, apply_visual_offset=False)
        assert (pure_x, pure_y) == pytest.approx((raw_x, raw_y), abs=0.1)
        adj_x, adj_y = tracker.estimate_player_screen_pos(1920, 1080, ppos, cb, apply_visual_offset=True)
        assert adj_x == pytest.approx(1280.0, abs=1.0)
        assert adj_y == pytest.approx(756.0, abs=1.0)

        # Persistent calibration retains calibrated torso offset across elapsed time within the same map
        tracker._last_vis_time = time.monotonic() - 10.0
        persisted_x, persisted_y = tracker.estimate_player_screen_pos(1920, 1080, ppos, cb, apply_visual_offset=True)
        assert persisted_x == pytest.approx(1280.0, abs=1.0)
        assert persisted_y == pytest.approx(756.0, abs=1.0)

        # Explicitly resetting the visual anchor (e.g. map change / re-identify) returns to pure camera estimate
        tracker.reset_visual_anchor()
        reset_x, reset_y = tracker.estimate_player_screen_pos(1920, 1080, ppos, cb, apply_visual_offset=True)
        assert (reset_x, reset_y) == pytest.approx((raw_x, raw_y), abs=0.1)
    finally:
        config.set("vision.camera.pixels_per_minimap_px", prev_scale)


def test_hud_name_parser_and_similarity():
    from src.vision.player_tracker import name_similarity, parse_hud_character_name
    from src.vision.stat_checker import OcrTextBox

    boxes = [
        OcrTextBox("LV.2", 0.95, 420.0, 1020.0, 460.0, 1040.0),
        OcrTextBox("Beginner", 0.96, 510.0, 1018.0, 580.0, 1034.0),
        OcrTextBox("HP 66/66", 0.92, 620.0, 1030.0, 710.0, 1045.0),
        OcrTextBox("ShiftGolf", 0.94, 510.0, 1042.0, 595.0, 1062.0),
    ]
    assert parse_hud_character_name(boxes) == "ShiftGolf"
    assert name_similarity("Sh1ftG0lf", "ShiftGolf") >= 0.80
    assert name_similarity("FASFGGG", "ShiftGolf") < 0.45


def test_player_screen_tracker_acquire_track_stranger_guard_and_occlusion():
    import cv2
    from src.core.config import config
    from src.core.context import context
    from src.vision.player_tracker import PlayerScreenTracker
    from src.vision.stat_checker import OcrTextBox

    def _draw_pill(img: np.ndarray, x: int, y: int, label: str, bg_bgr: tuple) -> int:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        w = tw + 12
        h = max(18, th + 10)
        dark = np.array(bg_bgr, dtype=np.float32) * 0.35
        img[y : y + h, x : x + w] = np.clip(dark, 0, 255).astype(np.uint8)
        cv2.putText(img, label, (x + 5, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
        return w

    ocr_calls = {"hud": 0, "cand": 0}

    def _mock_ocr(crop: np.ndarray):
        ch, cw = crop.shape[:2]
        # HUD box (3x upscaled 1920*0.14 = ~269 -> ~807px wide) vs pill crop
        if cw >= 500:
            ocr_calls["hud"] += 1
            return [
                OcrTextBox("Beginner", 0.96, 80.0, 20.0, 220.0, 42.0),
                OcrTextBox("ShiftGolf", 0.97, 80.0, 52.0, 240.0, 78.0),
            ]
        ocr_calls["cand"] += 1
        # Longer stranger name guarantees 3x cropped glyph width >= 250px vs ShiftGolf (~190..215px)
        label = "StrangerLongX" if cw >= 250 else "ShiftGolf"
        return [OcrTextBox(label, 0.95, 4.0, 4.0, cw - 4.0, ch - 4.0)]

    prev_enabled = config.get("vision.player_tracker.enabled", True)
    prev_name = config.get("vision.player_tracker.character_name", "")
    prev_hud_valid = context.hud_valid
    prev_mode = context.player_tracking_mode
    prev_det_name = context.player_name_detected

    config.set("vision.player_tracker.enabled", True)
    config.set("vision.player_tracker.character_name", "")
    context.hud_valid = True
    try:
        tracker = PlayerScreenTracker(ocr_fn=_mock_ocr)

        # Frame 1 (grass background): StrangerLongX + ShiftGolf both present; IGN auto-resolves via HUD OCR
        f1 = np.full((1080, 1920, 3), (45, 130, 60), dtype=np.uint8)
        _draw_pill(f1, 420, 560, "StrangerLongX", (45, 130, 60))
        w_own = _draw_pill(f1, 1250, 780, "ShiftGolf", (45, 130, 60))

        pos1 = tracker.update(
            f1,
            minimap_rect=(10, 10, 200, 130),
            camera_prior=(960.0, 583.0),
            detected_strangers=[(70, 80)],
            sync_ocr=True,
        )
        assert pos1 is not None
        assert context.player_name_detected == "ShiftGolf"
        assert context.player_tracking_mode == "visual"
        assert pos1[0] == pytest.approx(1250.0 + w_own * 0.5, abs=5.0)
        assert pos1[1] == pytest.approx(780.0 - 48.0, abs=5.0)
        locked_cand_calls = ocr_calls["cand"]

        # Frame 2 (ShiftGolf moved onto bright sky background): tracks purely via grayscale template (0 extra OCR)
        f2 = np.full((1080, 1920, 3), (225, 195, 145), dtype=np.uint8)
        f2[540:620, 380:580] = (45, 130, 60)
        _draw_pill(f2, 420, 560, "StrangerLongX", (45, 130, 60))
        _draw_pill(f2, 620, 520, "ShiftGolf", (225, 195, 145))

        pos2 = tracker.update(
            f2,
            minimap_rect=(10, 10, 200, 130),
            camera_prior=(620.0 + w_own * 0.5, 472.0),
            detected_strangers=[(70, 80)],
            sync_ocr=True,
        )
        assert pos2 is not None
        assert ocr_calls["cand"] == locked_cand_calls
        assert pos2[0] == pytest.approx(620.0 + w_own * 0.5, abs=5.0)
        assert pos2[1] == pytest.approx(520.0 - 48.0, abs=5.0)

        # Frame 3 (ShiftGolf occluded while StrangerLongX remains visible): drops cleanly to camera fallback
        f3 = np.full((1080, 1920, 3), (45, 130, 60), dtype=np.uint8)
        _draw_pill(f3, 420, 560, "StrangerLongX", (45, 130, 60))

        pos3 = tracker.update(
            f3,
            minimap_rect=(10, 10, 200, 130),
            camera_prior=(620.0 + w_own * 0.5, 472.0),
            detected_strangers=[(70, 80)],
            sync_ocr=True,
        )
        assert pos3 is None
        assert context.player_tracking_mode == "camera"
    finally:
        config.set("vision.player_tracker.enabled", prev_enabled)
        config.set("vision.player_tracker.character_name", prev_name)
        context.hud_valid = prev_hud_valid
        context.player_tracking_mode = prev_mode
        context.player_name_detected = prev_det_name


def test_health_bar_reader_hud_numbers_ocr_and_container_lock(tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context
    from src.vision.health import HealthBarReader
    from src.vision.stat_checker import OcrTextBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)

    def _mock_hud_ocr(_crop):
        return [
            OcrTextBox("HP [344/344]", 0.96, 40.0, 2.0, 260.0, 22.0),
            OcrTextBox("MP [463/463]", 0.96, 460.0, 2.0, 720.0, 22.0),
            OcrTextBox("EXP 527 [30.71%]", 0.95, 880.0, 2.0, 1070.0, 22.0),
        ]

    reader = HealthBarReader(ocr_fn=_mock_hud_ocr)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Full red HP bar, full blue MP bar, partial yellow EXP bar inside bottom HUD
    frame[692:704, 480:600] = (20, 20, 230)
    frame[692:704, 620:740] = (230, 60, 20)
    frame[692:704, 760:830] = (20, 210, 215)

    try:
        context.clear_health_numbers()
        hp, mp, exp = reader.analyze(frame)
        assert context.hud_valid is True
        assert hp > 85.0 and mp > 85.0 and exp > 20.0

        # Container width locks onto initial 100%-width bar; partial damage does not inflate to 100%
        damaged = frame.copy()
        damaged[692:704, 540:600] = (0, 0, 0)
        hp2, _, _ = reader.analyze(damaged)
        assert context.hud_valid is True
        assert hp2 == pytest.approx(50.0, abs=8.0)

        boxes = reader.get_cached_boxes()
        assert boxes is not None
        hp_box, mp_box, exp_box = boxes
        parsed = reader.read_hud_numbers_sync(frame, hp_box, mp_box, exp_box, hp_pct=hp, mp_pct=mp)
        assert parsed["hp_current"] == 344
        assert context.hp_current == 344 and context.hp_max == 344
        assert context.mp_current == 463 and context.mp_max == 463
        assert context.exp_value == 527
        assert context.exp_ocr_pct == pytest.approx(30.71, abs=0.05)
    finally:
        context.clear_health_numbers()


def test_player_tracker_one_shot_scan_empty_ocr_safety_and_reidentify(tmp_path, monkeypatch):
    import cv2
    from src.core.config import config
    from src.core.context import context
    from src.vision.player_tracker import PlayerScreenTracker
    from src.vision.stat_checker import OcrTextBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("vision.player_tracker.character_name", "")

    calls = {"hud": 0, "cand": 0}
    mode = {"hud_empty": True, "cand_empty": False}

    def _mock_ocr(crop: np.ndarray):
        ch, cw = crop.shape[:2]
        if cw >= 500:
            calls["hud"] += 1
            if mode["hud_empty"]:
                return []
            return [OcrTextBox("HeroAlpha", 0.96, 80.0, 40.0, 230.0, 66.0)]
        calls["cand"] += 1
        if mode["cand_empty"]:
            # Simulate unreadable pill text after lock -> must NOT wipe valid locked template
            return []
        return [OcrTextBox("HeroAlpha", 0.95, 4.0, 4.0, float(cw - 4), float(ch - 4))]

    f = np.full((1080, 1920, 3), (45, 130, 60), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize("HeroAlpha", cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    f[500 : 500 + max(18, th + 10), 900 : 900 + tw + 12] = (15, 45, 20)
    cv2.putText(f, "HeroAlpha", (905, 500 + max(18, th + 10) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1)

    tracker = PlayerScreenTracker(ocr_fn=_mock_ocr)
    context.hud_valid = True
    try:
        # 1. Initial empty HUD OCR is attempted only once across repeated frames (no endless spamming)
        tracker.update(f, minimap_rect=(10, 10, 200, 130), sync_ocr=True)
        tracker.update(f, minimap_rect=(10, 10, 200, 130), sync_ocr=True)
        assert calls["hud"] == 1
        assert context.player_name_source == "failed"

        # 2. Manual re-identify triggers fresh single-shot scan and locks template
        mode["hud_empty"] = False
        tracker.request_reidentify(manual_name=None)
        pos = tracker.update(f, minimap_rect=(10, 10, 200, 130), sync_ocr=True)
        assert pos is not None
        assert calls["hud"] == 2
        assert context.player_name_detected == "HeroAlpha"
        assert context.player_nameplate_locked is True

        # 3. Empty candidate OCR does not destroy solo/verified lock
        mode["cand_empty"] = True
        tracker._template_verified_by_name = False
        tracker.update(f, minimap_rect=(10, 10, 200, 130), sync_ocr=True)
        assert context.player_nameplate_locked is True

        # 4. Manual override re-identify updates source cleanly
        tracker.request_reidentify(manual_name="ShiftGolf")
        assert context.player_name_detected == "ShiftGolf"
        assert context.player_name_source == "manual"
    finally:
        tracker.reset(keep_hud_name=False)


def test_minimap_platform_bounds_estimation_and_ui_margin_rejection(tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    tracker = MinimapTracker()

    # Build 90x100 minimap crop: bright pale-blue border left x=0..17 (high v_grad >= 12), walkable green platform x=20..70 at y=60
    mm = np.full((90, 100, 3), (36, 40, 44), dtype=np.uint8)
    mm[:, 0:18] = (230, 195, 165)          # pale-blue UI chrome on left
    mm[:, 86:100] = (230, 195, 165)        # pale-blue UI chrome on right
    mm[59:63, 20:71] = (45, 155, 85)       # horizontal grass/dirt platform span [20..70]
    mm[55:59, 44:48] = (0, 240, 255)       # yellow player dot at (~46, 57)

    try:
        tracker.update(mm)  # Warm static bg & fallback sanity
        bounds = tracker.estimate_current_platform_bounds(mm, player_pos=(46.0, 57.0), content_bounds=(18, 10, 68, 75))
        assert bounds is not None
        left_x, right_x, foot_y = bounds
        assert 18.0 <= left_x <= 23.0
        assert 67.0 <= right_x <= 72.0
        assert 56.0 <= foot_y <= 63.0
    finally:
        context.set_current_platform_bounds(None)


def test_yolo_detector_hysteresis_and_raw_debug_candidates(tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import DetectionBox, context
    from src.vision.detector import OnnxYoloDetector

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("vision.detection.confidence_threshold", 0.60)
    config.set("vision.detection.candidate_confidence_threshold", 0.25)
    config.set("vision.detection.hysteresis_enabled", True)
    config.set("vision.detection.track_keep_confidence", 0.35)
    config.set("vision.detection.track_max_missed_frames", 2)

    det = OnnxYoloDetector()
    det.conf_threshold = 0.60
    det.reset_tracks()
    try:
        # Tick 1: strong mob (0.78 -> detected) + weak noise candidate (0.28 -> below_threshold)
        strong = DetectionBox("mob", 0.78, (400, 400, 460, 460), (430, 430), 0.0)
        weak_noise = DetectionBox("mob", 0.28, (900, 400, 950, 450), (925, 425), 0.0)
        active, annotated = det._apply_hysteresis_and_annotate([strong, weak_noise])
        context.detected_mobs = active
        context.raw_yolo_detections = annotated
        assert len(context.detected_mobs) == 1
        assert context.detected_mobs[0].status == "detected"
        assert len(context.raw_yolo_detections) == 2
        assert any(b.status == "below_threshold" for b in context.raw_yolo_detections)

        # Tick 2: tracked mob dips to 0.42 (between 0.35 keep and 0.60 main threshold) -> kept via hysteresis!
        dipped = DetectionBox("mob", 0.42, (404, 400, 464, 460), (434, 430), 0.0)
        active, annotated = det._apply_hysteresis_and_annotate([dipped])
        context.detected_mobs = active
        context.raw_yolo_detections = annotated
        assert len(context.detected_mobs) == 1
        assert context.detected_mobs[0].status == "tracked"

        # Tick 3: brief 1-frame drop -> grace ghost hold keeps box stable
        active, annotated = det._apply_hysteresis_and_annotate([])
        context.detected_mobs = active
        context.raw_yolo_detections = annotated
        assert len(context.detected_mobs) == 1
        assert context.detected_mobs[0].status == "ghost"

        # Tick 4-5: exceeds track_max_missed_frames (2) -> retired cleanly
        det._apply_hysteresis_and_annotate([])
        active, annotated = det._apply_hysteresis_and_annotate([])
        context.detected_mobs = active
        context.raw_yolo_detections = annotated
        assert len(context.detected_mobs) == 0
    finally:
        det.reset_tracks()
        context.detected_mobs = []
        context.raw_yolo_detections = []


def test_yolo_postprocess_allows_item_when_auto_loot_enabled(tmp_path, monkeypatch):
    from src.core.config import config

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)  # target_classes = ["mob"]

    detector = OnnxYoloDetector()
    if "item" not in detector.class_names or "mob" not in detector.class_names:
        detector.class_names = ["character", "environment", "item", "mob", "npc", "ui"]
    mob_idx = detector.class_names.index("mob")
    item_idx = detector.class_names.index("item")
    num_channels = 4 + len(detector.class_names)

    raw = np.zeros((1, num_channels, max(num_channels + 1, 8)), dtype=np.float32)
    raw[0, 0:4, 0] = [300.0, 500.0, 40.0, 40.0]
    raw[0, 4 + mob_idx, 0] = 0.88
    raw[0, 0:4, 1] = [500.0, 520.0, 28.0, 28.0]
    raw[0, 4 + item_idx, 1] = 0.84

    prev_en = config.get("combat.auto_loot.enabled", False)
    prev_seek = config.get("combat.auto_loot.yolo_seek_enabled", True)
    try:
        # With auto_loot disabled, target_classes=["mob"] keeps items filtered out cleanly
        config.set("combat.auto_loot.enabled", False)
        config.set("combat.auto_loot.yolo_seek_enabled", True)
        boxes_off = detector._postprocess(raw, orig_w=1920, orig_h=1080, scale=1.0, pad=(0, 0))
        assert [b.class_name for b in boxes_off] == ["mob"]

        # With auto_loot + yolo_seek enabled, "item" passes automatically without changing profile YAML
        config.set("combat.auto_loot.enabled", True)
        boxes_on = detector._postprocess(raw, orig_w=1920, orig_h=1080, scale=1.0, pad=(0, 0))
        classes_on = {b.class_name for b in boxes_on}
        assert classes_on == {"mob", "item"}
    finally:
        config.set("combat.auto_loot.enabled", prev_en)
        config.set("combat.auto_loot.yolo_seek_enabled", prev_seek)


def test_yolo_moving_item_promoted_to_mob_velocity_ghost_and_hp_bar_fallback():
    from src.core.config import config
    from src.core.context import DetectionBox, context
    from src.vision.health import scan_combat_zone_mob_hp_bars

    det = OnnxYoloDetector()
    det.conf_threshold = 0.50
    det.reset_tracks()

    try:
        # 1. Moving "item" (horizontal displacement >= 6px) is promoted to "mob" (items stay fixed in X)
        t1_item = DetectionBox("item", 0.68, (500, 420, 536, 452), (518, 436), 0.0)
        active1, _ = det._apply_hysteresis_and_annotate([t1_item])
        assert len(active1) == 1
        assert active1[0].class_name == "item"
        assert active1[0].is_moving_x is False

        # Next frame: object crawls 12px right while still classified as "item" by raw YOLO
        t2_item = DetectionBox("item", 0.66, (512, 420, 548, 452), (530, 436), 0.0)
        active2, _ = det._apply_hysteresis_and_annotate([t2_item])
        assert len(active2) == 1
        assert active2[0].class_name == "mob"
        assert active2[0].is_moving_x is True

        # 2. Velocity-extrapolated ghost advances box center forward on 1-frame drop instead of lagging behind
        active3, _ = det._apply_hysteresis_and_annotate([])
        assert len(active3) == 1
        assert active3[0].status == "ghost"
        assert active3[0].center[0] > 530

        # 3. Standalone overhead HP bar near player synthesizes an "hp_bar_locked" mob when YOLO misses overlapping mob
        frame = np.full((600, 900, 3), 80, dtype=np.uint8)
        # Draw a 46x6 monster HP bar with 1px dark border and 60% bright green fill above player at (450, 360)
        bx1, by1, bw, bh = 428, 300, 46, 6
        frame[by1 : by1 + bh, bx1 : bx1 + bw] = (18, 18, 18)
        fill_w = int((bw - 2) * 0.60)
        frame[by1 + 1 : by1 + bh - 1, bx1 + 1 : bx1 + 1 + fill_w] = (20, 235, 45)
        frame[by1 + 1 : by1 + bh - 1, bx1 + 1 + fill_w : bx1 + bw - 1] = (35, 35, 35)

        synth_mobs = scan_combat_zone_mob_hp_bars(frame, (450.0, 360.0), [])
        assert len(synth_mobs) == 1
        locked = synth_mobs[0]
        assert locked.class_name == "mob"
        assert locked.status == "hp_bar_locked"
        assert locked.hp_ratio is not None and 0.45 <= locked.hp_ratio <= 0.75
    finally:
        det.reset_tracks()
        context.detected_mobs = []
        context.raw_yolo_detections = []


def test_yolo_uses_one_full_frame_pass_and_one_threshold(monkeypatch):
    from types import SimpleNamespace

    from src.core.config import config
    from src.core.context import AppContext
    from src.vision import detector as detector_module

    detector = OnnxYoloDetector()
    detector.class_names = ["mob", "item"]
    detector.input_size = (640, 640)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    full_frames = []
    inference_calls = []
    preprocess = detector._preprocess

    def record_frame(pixels, size):
        full_frames.append(pixels)
        return preprocess(pixels, size)

    def infer(_, feeds):
        inference_calls.append(feeds)
        output = np.zeros((1, 6, 12), dtype=np.float32)
        output[0, :, 0] = (60, 335, 20, 22, 0.52, 0)
        # Move a target near the right edge between frames to rule out cached boxes.
        output[0, :, 1] = (625 - 5 * len(inference_calls), 335, 20, 22, 0.52, 0)
        output[0, :, 2] = (320, 340, 20, 22, 0.40, 0)
        return [output]

    settings = {
        "vision.detection.confidence_threshold": 0.48,
        "vision.detection.target_classes": ["mob"],
        "vision.detection.partition_enabled": True,
        "vision.detection.far_confidence_threshold": 0.95,
    }
    get_config = config.get
    monkeypatch.setattr(config, "get", lambda key, default=None: settings.get(key, get_config(key, default)))
    monkeypatch.setattr(detector_module, "context", AppContext())
    monkeypatch.setattr(detector_module, "scan_combat_zone_mob_hp_bars", lambda *args, **kwargs: [])
    monkeypatch.setattr(detector, "_preprocess", record_frame)
    monkeypatch.setattr(detector, "session", SimpleNamespace(run=infer))

    for cycle in (1, 2, 3):
        boxes = detector.detect(frame)
        assert len(inference_calls) == len(full_frames) == cycle
        assert full_frames[-1] is frame
        assert sorted(box.center for box in boxes) == [(120, 390), (1250 - 10 * cycle, 390)]
        assert [box.status for box in detector_module.context.raw_yolo_detections].count("below_threshold") == 1


def test_classic_mob_appearance_recognizes_held_out_sprites(monkeypatch):
    from pathlib import Path

    import cv2
    import yaml

    from src.core.config import config
    from src.core.context import AppContext
    from src.vision import detector as detector_module

    tests = Path(__file__).resolve().parent
    profile_path = tests.parent / "config/profiles/mscw.yaml"
    settings = yaml.safe_load(profile_path.read_text(encoding="utf-8"))["vision"]["detection"]["mob_appearance"]
    width, height = settings["frame_size"]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for name, x, y in (("snail_holdout", 905, 330), ("mushroom_holdout", 1160, 200), ("graffiti_negative", 480, 422)):
        crop = cv2.imread(str(tests / "fixtures/mob_detection" / f"classic_{name}.png"))
        assert crop is not None
        h, w = crop.shape[:2]
        frame[y:y + h, x:x + w] = crop

    values = {
        "active_profile": "mscw_classic",
        "vision.detection.mob_appearance": settings,
        "vision.detection.confidence_threshold": 0.82,
        "vision.detection.target_classes": ["mob"],
    }
    get = config.get
    monkeypatch.setattr(config, "get", lambda key, default=None: values.get(key, get(key, default)))
    monkeypatch.setattr(detector_module, "context", AppContext())
    monkeypatch.setattr(detector_module, "scan_combat_zone_mob_hp_bars", lambda *args, **kwargs: [])
    monkeypatch.setattr(OnnxYoloDetector, "_init_session", lambda self: None)
    detector = OnnxYoloDetector()

    detected = detector.detect(frame)
    assert all(box.class_name == "mob" for box in detected)
    assert sorted(box.center for box in detected) == [(951, 372), (1140, 397), (1216, 244)]

    detector.reset_tracks()
    assert detector.detect(frame[:-1]) == []

    values["active_profile"] = "mscw_modern"
    values["vision.detection.mob_appearance"] = None
    assert detector.detect(frame) == []


def test_health_bar_cached_fast_path_and_change_driven_ocr(monkeypatch):
    from src.core.context import context
    from src.vision.stat_checker import OcrTextBox

    ocr_calls = {"n": 0}

    def _mock_ocr(_crop):
        ocr_calls["n"] += 1
        return [
            OcrTextBox("HP [344/344]", 0.96, 40.0, 2.0, 260.0, 22.0),
            OcrTextBox("MP [463/463]", 0.96, 460.0, 2.0, 720.0, 22.0),
            OcrTextBox("EXP 527 [30.71%]", 0.95, 880.0, 2.0, 1070.0, 22.0),
        ]

    reader = HealthBarReader(ocr_fn=_mock_ocr)
    find_calls = {"n": 0}
    orig_find = reader._find_dynamic_bar_pair

    def _spy_find(f):
        find_calls["n"] += 1
        return orig_find(f)

    monkeypatch.setattr(reader, "_find_dynamic_bar_pair", _spy_find)

    # Intercept async worker synchronously to deterministically count OCR triggers
    sync_triggers = {"n": 0}

    class _SyncThread:
        def __init__(self, target=None, name=None, daemon=None):
            self._target = target

        def start(self):
            sync_triggers["n"] += 1
            if self._target:
                self._target()

    monkeypatch.setattr("src.vision.health.threading.Thread", _SyncThread)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[692:704, 480:600] = (20, 20, 230)
    frame[692:704, 620:740] = (230, 60, 20)
    frame[692:704, 760:830] = (20, 210, 215)

    try:
        context.clear_health_numbers()
        reader.analyze(frame)
        assert find_calls["n"] == 1
        assert sync_triggers["n"] == 1
        assert ocr_calls["n"] == 1

        # Repeated stable frames must reuse cached geometry (`_find_dynamic_bar_pair` = 0 extra)
        # AND must not spam async OCR while HP/MP/EXP remain unchanged
        for _ in range(4):
            reader.analyze(frame)
        assert find_calls["n"] == 1
        assert sync_triggers["n"] == 1
        assert ocr_calls["n"] == 1
    finally:
        context.clear_health_numbers()


def test_player_tracker_online_mirror_facing_detection(tmp_path, monkeypatch):
    import cv2
    from src.core.config import config
    from src.core.context import context
    from src.vision.player_tracker import PlayerScreenTracker
    from src.vision.stat_checker import OcrTextBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    tracker = PlayerScreenTracker(
        ocr_fn=lambda _img: [OcrTextBox("ShiftGolf", 0.96, 10.0, 2.0, 86.0, 22.0)]
    )
    tracker.request_reidentify(manual_name="ShiftGolf")

    def _make_sprite_frame(facing: str, cx: int = 640, ny1: int = 440) -> np.ndarray:
        frame = np.full((720, 1280, 3), (120, 145, 165), dtype=np.uint8)
        frame[460:, :] = (55, 85, 45)
        # Nameplate pill directly under character
        nx1, nx2 = cx - 42, cx + 42
        ny2 = ny1 + 18
        cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (24, 24, 28), -1)
        cv2.putText(frame, "ShiftGolf", (nx1 + 6, ny2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)
        # Asymmetric character silhouette directly above nameplate ([ny1 - 48 : ny1 - 5])
        sprite = np.full((44, 44, 3), (120, 145, 165), dtype=np.uint8)
        cv2.rectangle(sprite, (14, 6), (28, 36), (180, 90, 30), -1)     # blue body/hair
        cv2.rectangle(sprite, (24, 12), (32, 18), (240, 240, 240), -1)  # eyes facing right
        cv2.rectangle(sprite, (27, 22), (42, 26), (30, 210, 250), -1)   # bright weapon extending right
        cv2.rectangle(sprite, (5, 16), (13, 30), (40, 40, 140), -1)     # cape extending back left
        if facing == "left":
            sprite = cv2.flip(sprite, 1)
        x0 = cx - 22
        y0 = ny1 - 48
        frame[y0 : y0 + 44, x0 : x0 + 44] = sprite
        return frame

    try:
        context.set_facing(None)
        # Frames 1..3: sustained rightward walk (2 monotonic velocity steps) teaches mirror template
        f_r1 = _make_sprite_frame("right", cx=624)
        pos1 = tracker.update(f_r1, minimap_rect=(10, 10, 180, 120), sync_ocr=True, player_pos=(40.0, 80.0))
        assert pos1 is not None
        f_r2 = _make_sprite_frame("right", cx=634)
        pos2 = tracker.update(f_r2, minimap_rect=(10, 10, 180, 120), sync_ocr=True, player_pos=(41.5, 80.0))
        assert pos2 is not None
        f_r3 = _make_sprite_frame("right", cx=642)
        pos3 = tracker.update(f_r3, minimap_rect=(10, 10, 180, 120), sync_ocr=True, player_pos=(43.0, 80.0))
        assert pos3 is not None
        assert context.facing_direction == "right"

        # Frame 4: stationary character turns LEFT (zero motion, zero key hint) -> mirror detector detects LEFT visually
        f_left = _make_sprite_frame("left", cx=642)
        pos4 = tracker.update(f_left, minimap_rect=(10, 10, 180, 120), sync_ocr=True, player_pos=(43.0, 80.0))
        assert pos4 is not None
        assert context.facing_direction == "left"
        assert context.facing_source == "visual"

        # Frame 5: turns RIGHT again in place -> visual template detects RIGHT cleanly
        f_right = _make_sprite_frame("right", cx=642)
        pos5 = tracker.update(f_right, minimap_rect=(10, 10, 180, 120), sync_ocr=True, player_pos=(43.0, 80.0))
        assert pos5 is not None
        assert context.facing_direction == "right"
        assert context.facing_source == "visual"
    finally:
        tracker.reset(keep_hud_name=False)
        context.set_facing(None)


def test_minimap_one_shot_flat_slope_extraction_persistence_and_safe_zone(tmp_path, monkeypatch):
    import cv2
    from src.core.config import config
    from src.core.context import context
    from src.vision.minimap import MinimapTracker

    # Exercise the generic synthetic tracker independently of the calibrated game client.
    import copy
    monkeypatch.setattr(config, "_config", copy.deepcopy(config.raw))
    config.set("vision.minimap.require_profile_templates", False)
    config.set("vision.minimap.map_title", None)
    cache_root = tmp_path / "maps"
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    prev_auto = config.get("vision.minimap.auto_detect", True)
    prev_manual = config.get("vision.minimap.manual_bounds", [10, 35, 200, 150])
    prev_cache_dir = config.get("vision.minimap.map_cache_dir", "config/maps")
    prev_settle = config.get("vision.minimap.map_scan_settle_frames", 2)

    def _build_map_frame(map_kind: str, dot_x: int, dot_y: int) -> np.ndarray:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rx, ry, rw, rh = 10, 10, 180, 130
        mm = np.full((rh, rw, 3), (38, 42, 48), dtype=np.uint8)
        # Bright minimap header bar
        mm[0:22, :] = (135, 145, 160)
        if map_kind == "A":
            cv2.rectangle(mm, (18, 4), (95, 16), (240, 240, 240), -1)
            # Flat top platform y=48..51, x in [24..135]
            mm[48:52, 24:136] = (75, 185, 95)
            # Sloped ramp descending smoothly rightwards: y = 84 + 0.3*(x - 30), x in [30..130]
            for x in range(30, 131):
                y_top = int(round(84 + 0.25 * (x - 30)))
                mm[y_top : y_top + 4, x] = (90, 175, 120)
        else:
            cv2.rectangle(mm, (30, 4), (150, 16), (40, 220, 245), -1)
            mm[62:66, 20:155] = (110, 160, 210)

        # Saturated yellow player dot (BGR yellow = (0, 245, 255))
        cv2.circle(mm, (dot_x, dot_y), 3, (0, 245, 255), -1)
        frame[ry : ry + rh, rx : rx + rw] = mm
        return frame

    try:
        config.set("vision.minimap.auto_detect", False)
        config.set("vision.minimap.manual_bounds", [10, 10, 180, 130])
        config.set("vision.minimap.map_cache_dir", str(cache_root))
        config.set("vision.minimap.map_scan_settle_frames", 2)

        tracker = MinimapTracker()
        # Frame 1 & 2 on Map A settle cleanly -> 1 one-shot full-map scan covering flat + slope
        tracker.update(_build_map_frame("A", dot_x=50, dot_y=87))
        assert context.minimap_scan_status == "settling"
        assert tracker._map_scan_count == 0

        tracker.update(_build_map_frame("A", dot_x=54, dot_y=88))
        assert tracker._map_scan_count == 1
        assert context.minimap_scan_status == "scanned"
        assert context.minimap_map_id.startswith("map_180x130_")
        kinds = {p["kind"] for p in context.minimap_platforms}
        assert "flat" in kinds
        assert "slope" in kinds

        # Slope elevation interpolates cleanly as player walks rightwards along ramp without any re-scan!
        tracker.update(_build_map_frame("A", dot_x=110, dot_y=102))
        b_slope = context.current_platform_bounds
        assert b_slope is not None
        assert b_slope[0] <= 35.0 and b_slope[1] >= 125.0
        assert 100.0 <= b_slope[2] <= 108.0
        for px in (60, 68, 76, 84):
            tracker.update(_build_map_frame("A", dot_x=px, dot_y=46))
        assert tracker._map_scan_count == 1
        assert context.current_platform_bounds is not None
        assert abs(context.current_platform_bounds[2] - 48.0) <= 1.5

        # Switch to Map B -> settles and scans Map B once
        tracker.update(_build_map_frame("B", dot_x=50, dot_y=60))
        tracker.update(_build_map_frame("B", dot_x=56, dot_y=60))
        assert tracker._map_scan_count == 2
        map_b_id = context.minimap_map_id
        assert map_b_id != ""

        # Simulate app restart: fresh MinimapTracker entering Map A loads JSON cache immediately with 0 scans!
        restarted = MinimapTracker()
        restarted.update(_build_map_frame("A", dot_x=70, dot_y=46))
        assert restarted._map_scan_count == 0
        assert context.minimap_scan_status == "cached"
        assert context.current_platform_bounds is not None

        # Toggle Map A as non-combat safe zone -> bounds disabled & persisted across restart
        assert restarted.toggle_current_map_safe_zone(True) is True
        assert context.minimap_is_safe_zone is True
        assert context.current_platform_bounds is None

        restarted_again = MinimapTracker()
        restarted_again.update(_build_map_frame("A", dot_x=70, dot_y=46))
        assert restarted_again._map_scan_count == 0
        assert context.minimap_is_safe_zone is True
        assert context.current_platform_bounds is None

        # Explicit user rescan clears transient readiness and executes one fresh scan cleanly
        restarted_again.rescan_current_map()
        restarted_again.update(_build_map_frame("A", dot_x=70, dot_y=46))
        restarted_again.update(_build_map_frame("A", dot_x=74, dot_y=46))
        assert restarted_again._map_scan_count == 1
    finally:
        config.set("vision.minimap.auto_detect", prev_auto)
        config.set("vision.minimap.manual_bounds", prev_manual)
        config.set("vision.minimap.map_cache_dir", prev_cache_dir)
        config.set("vision.minimap.map_scan_settle_frames", prev_settle)
        context.set_minimap_map_state("", [], False, "idle")
        context.set_current_platform_bounds(None)


def test_player_tracker_rope_climbing_and_prone_left_right_facing():
    import cv2
    from src.core.context import context
    from src.vision.player_tracker import OcrTextBox, PlayerScreenTracker

    def _fake_ocr(crop):
        if crop.shape[0] > 60:
            return [OcrTextBox(text="ShiftGolf", score=0.96, x1=12, y1=6, x2=98, y2=22)]
        return [OcrTextBox(text="ShiftGolf", score=0.95, x1=4, y1=2, x2=crop.shape[1] - 4, y2=crop.shape[0] - 2)]

    tracker = PlayerScreenTracker(ocr_fn=_fake_ocr)
    tracker.reset(keep_hud_name=False)

    def _make_pose_frame(pose: str, cx: int = 640, ny1: int = 410) -> np.ndarray:
        frame = np.full((720, 1280, 3), (125, 145, 160), dtype=np.uint8)
        # Mild rock grain background
        rng = np.random.default_rng(7)
        noise = rng.integers(-6, 7, size=(720, 1280, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Bottom HUD nameplate
        cv2.rectangle(frame, (300, 690), (420, 712), (24, 24, 24), -1)
        cv2.putText(frame, "ShiftGolf", (312, 706), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)

        # In-world nameplate pill
        nx1, nx2 = cx - 42, cx + 42
        ny2 = ny1 + 18
        cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (24, 24, 28), -1)
        cv2.putText(frame, "ShiftGolf", (nx1 + 6, ny2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)

        if pose in ("stand_right", "stand_left"):
            sprite = frame[ny1 - 48 : ny1 - 4, cx - 22 : cx + 22].copy()
            cv2.rectangle(sprite, (14, 6), (28, 36), (180, 90, 30), -1)
            cv2.rectangle(sprite, (24, 12), (32, 18), (240, 240, 240), -1)
            cv2.rectangle(sprite, (27, 22), (42, 26), (30, 210, 250), -1)
            if pose == "stand_left":
                sprite = cv2.flip(sprite, 1)
            frame[ny1 - 48 : ny1 - 4, cx - 22 : cx + 22] = sprite
        elif pose == "climb":
            # Vertical rope strip passing straight above head & below nameplate (col cx+1)
            cv2.rectangle(frame, (cx - 1, ny1 - 110), (cx + 2, ny1 - 42), (45, 55, 70), -1)
            cv2.rectangle(frame, (cx - 1, ny2 + 2), (cx + 2, ny2 + 46), (45, 55, 70), -1)
            # Symmetric back-view sprite clinging to rope
            cv2.rectangle(frame, (cx - 10, ny1 - 44), (cx + 11, ny1 - 8), (65, 75, 95), -1)
            cv2.rectangle(frame, (cx - 5, ny1 - 36), (cx + 6, ny1 - 24), (205, 195, 175), -1)
        elif pose in ("prone_left", "prone_right"):
            # Upper region (ny1-72 .. ny1-36) remains clean background while lowered body lies at ny1-32 .. ny1-4
            block = frame[ny1 - 34 : ny1 - 4, cx - 26 : cx + 26].copy()
            # Detailed dark helmet + hair + white face + dark outline on RIGHT side first, thin flat tail on LEFT
            cv2.rectangle(block, (28, 4), (48, 26), (28, 32, 40), -1)
            cv2.rectangle(block, (34, 8), (46, 20), (235, 225, 210), -1)
            cv2.rectangle(block, (40, 11), (45, 16), (25, 25, 30), -1)
            cv2.rectangle(block, (6, 18), (27, 24), (110, 125, 140), -1)  # low-contrast body/legs
            if pose == "prone_left":
                block = cv2.flip(block, 1)
            frame[ny1 - 34 : ny1 - 4, cx - 26 : cx + 26] = block

        return frame

    try:
        context.set_facing(None)
        # 1. Calibrate standing facing via rightward movement
        for i, x_mm in enumerate((40.0, 41.5, 43.0)):
            assert tracker.update(
                _make_pose_frame("stand_right", cx=624 + i * 8),
                minimap_rect=(10, 10, 180, 120),
                sync_ocr=True,
                player_pos=(x_mm, 80.0),
            ) is not None
        assert context.facing_direction == "right"
        assert context.player_pose == "stand"

        # 2. Stationary mid-rope climbing -> detected visually as 'climbing' (never false left/right)
        assert tracker.update(
            _make_pose_frame("climb", cx=640),
            minimap_rect=(10, 10, 180, 120),
            sync_ocr=True,
            player_pos=(43.0, 80.0),
        ) is not None
        assert context.facing_direction == "climbing"
        assert context.player_pose == "climbing"

        # 3. Lying prone LEFT (stationary, zero key hint) -> detected as 'left' + pose='prone'
        assert tracker.update(
            _make_pose_frame("prone_left", cx=640),
            minimap_rect=(10, 10, 180, 120),
            sync_ocr=True,
            player_pos=(43.0, 80.0),
        ) is not None
        assert context.player_pose == "prone"
        assert context.facing_direction == "left"

        # 4. Lying prone RIGHT (mirrored) -> detected as 'right' + pose='prone'
        assert tracker.update(
            _make_pose_frame("prone_right", cx=640),
            minimap_rect=(10, 10, 180, 120),
            sync_ocr=True,
            player_pos=(43.0, 80.0),
        ) is not None
        assert context.player_pose == "prone"
        assert context.facing_direction == "right"
    finally:
        tracker.reset(keep_hud_name=False)
        context.set_facing(None)



def test_hud_discards_ocr_pair_that_contradicts_a_full_bar():
    from src.gui.perception_supply_panel import _format_bar_value
    from src.vision.health import parse_hud_bar_numbers_from_boxes
    from src.vision.stat_checker import OcrTextBox

    boxes = [
        OcrTextBox("HP 1376/3761", 0.99, 5, 1, 85, 17),
        OcrTextBox("MP 507/507", 0.99, 105, 1, 185, 17),
    ]
    actual = parse_hud_bar_numbers_from_boxes(boxes, (0, 100), (100, 200), (200, 300), 100, 100)
    assert actual["hp_current"] is None
    assert actual["hp_max"] is None
    assert (actual["mp_current"], actual["mp_max"]) == (507, 507)
    assert _format_bar_value(1376, 3761, 100) == "100.0%"
