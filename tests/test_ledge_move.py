"""Offline tests for local connected-ledge detection, crossing, and safety."""
import json
from pathlib import Path
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
import yaml

from src.decision.ledge_move import (
    LedgeMover,
    confirm_connected_small_step,
    detect_ledges,
    ledge_settings,
)
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from tools import trial_v14

SKY = (35, 30, 28)
BODY = (65, 110, 150)
LIP = (145, 200, 240)
WALL_CRACK = (38, 66, 95)


def _load_assassin_cfg():
    job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())
    return ledge_settings(job)


def _load_real_masks_and_rock():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    v09 = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
    masks = (*base["vision"]["detection"]["motion"]["ignore_rects"], *v09["ramp_support"]["occlusions"])
    return masks, v09["rock_path"]


def _make_pipe_and_actor(floor_strategy="same", job_name="assassin", character="assassin_main"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    if job_name == "assassin":
        profile = resolve(base, job_name, character, attack_key="jump+a", execute=True)
    else:
        profile = dict(base)
        job = yaml.safe_load((ROOT / f"config/profiles/mscw_classic/jobs/{job_name}.yaml").read_text())
        char = yaml.safe_load((ROOT / "config/profiles/mscw_classic/characters/shiftgolf.yaml").read_text())
        profile["loadout"] = {"job": job, "character": char}
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(profile, (500, 610), Mock(waiting=False), executing=False, floor_strategy=floor_strategy)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    pipe.route.until = 120.0
    pipe.route.home = 600
    keys = Mock()
    ex = ex_cls(
        keys, profile["keybindings"],
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        pipe.policy.cfg, lambda: None, 500.0, 25.0,
        clock=Mock(return_value=0.0), cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=Mock(), supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys


def _draw_floor_block(img, x0, x1, y_top, y_bot=740, textured=True):
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y_top, y_bot = max(0, y_top), min(img.shape[0], y_bot)
    img[y_top:y_bot, x0:x1] = BODY
    if textured:
        for x in range(x0, x1, 14):
            img[y_top + 4:y_bot, x:min(x1, x + 2)] = WALL_CRACK
    img[y_top:min(y_bot, y_top + 4), x0:x1] = LIP


def _canvas():
    return np.full((796, 1366, 3), SKY, dtype=np.uint8)


def _base_row(x=700, left=400, right=760, feet=603, facing="right", action="pause", reason="narrow_support", **extra):
    row = dict(
        phase="combat",
        position=(x, feet + 10),
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet),
        camera=dict(view="stable"),
        **command(action, reason, facing if action in ("left", "right") else None),
    )
    row.update(extra)
    return row


def test_config_isolated_to_assassin_and_same_mode():
    cfg = _load_assassin_cfg()
    assert cfg is not None
    magician = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/magician.yaml").read_text())
    assert ledge_settings(magician) is None
    assert ledge_settings({"ledge_move": {"enabled": False}}) is None

    pipe_same, _, _ = _make_pipe_and_actor(floor_strategy="same")
    assert pipe_same.route.ledge is not None
    pipe_auto, _, _ = _make_pipe_and_actor(floor_strategy="auto")
    assert pipe_auto.route.ledge is None
    pipe_mag, _, _ = _make_pipe_and_actor(floor_strategy="same", job_name="magician")
    assert pipe_mag.route.ledge is None


@pytest.mark.skipif(not all((ROOT / "tests/fixtures/recordings_assassin" / name).exists() for name in (
    "record_20261222_221035/231.jpg", "record_20261222_221035/907.jpg",
    "record_20261222_222142/35.jpg", "record_20261222_222142/36.jpg",
    "record_20261222_222142/131.jpg", "record_20261222_222142/627.jpg",
    "record_20261222_201529/41.jpg", "norecord_20261222_222044/final.jpg",
)), reason="local patrol recordings unavailable")
def test_real_recording_positive_and_negative_samples():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()

    # norecord_20261222_222044/final.jpg: clear connected +60px UP step right ahead.
    final_img = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/norecord_20261222_222044/final.jpg"))
    assert final_img is not None
    cands = detect_ledges(final_img, dict(left=421, right=821, x=738, feet=606), masks, rock_cfg, cfg)
    assert len(cands) == 1
    c = cands[0]
    assert (c.side, c.kind, c.floor_connected) == ("right", "up", True)
    assert -64 <= c.dy <= -55 and c.landing_width >= cfg["min_landing_px"] and c.distance <= cfg["up_takeoff_max_px"]

    # record_20261222_221035: narrow_support triggers right UP step; frame 907 mist is rejected.
    d221035 = json.loads((ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/trial.json").read_text())
    rows_221035 = {r["frame"]: r for r in d221035["rows"]}
    im231 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/231.jpg"))
    c231 = detect_ledges(im231, rows_221035[231]["platform"], masks, rock_cfg, cfg)
    assert len(c231) == 1 and c231[0].side == "right" and c231[0].kind == "up" and -64 <= c231[0].dy <= -55
    im907 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/907.jpg"))
    assert detect_ledges(im907, rows_221035[907]["platform"], masks, rock_cfg, cfg) == []

    # record_20261222_222142: explore frames 35/36 detect real step; frames 131/627 mist rejected.
    d222142 = json.loads((ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/trial.json").read_text())
    rows_222142 = {r["frame"]: r for r in d222142["rows"]}
    for fno in (35, 36):
        im = cv2.imread(str(ROOT / f"tests/fixtures/recordings_assassin/record_20261222_222142/{fno}.jpg"))
        hits = detect_ledges(im, rows_222142[fno]["platform"], masks, rock_cfg, cfg)
        assert len(hits) == 1 and hits[0].side == "right" and hits[0].kind == "up" and -64 <= hits[0].dy <= -55
    for fno in (131, 627):
        im = cv2.imread(str(ROOT / f"tests/fixtures/recordings_assassin/record_20261222_222142/{fno}.jpg"))
        assert detect_ledges(im, rows_222142[fno]["platform"], masks, rock_cfg, cfg) == []

    # record_20261222_201529: heavy mist over frame 41 stays safely conservative (no blind jump).
    d201529 = json.loads((ROOT / "tests/fixtures/recordings_assassin/record_20261222_201529/trial.json").read_text())
    rows_201529 = {r["frame"]: r for r in d201529["rows"]}
    im41 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_201529/41.jpg"))
    assert detect_ledges(im41, rows_201529[41]["platform"], masks, rock_cfg, cfg) == []


@pytest.mark.skipif(not all((ROOT / "tests/fixtures/recordings_assassin" / name).exists() for name in (
    "record_20261222_221035/213.jpg", "record_20261222_221035/214.jpg",
    "record_20261222_222142/31.jpg", "record_20261222_222142/35.jpg", "record_20261222_222142/36.jpg",
)), reason="local patrol recordings unavailable")
def test_real_samples_drive_mover_approach_and_hop():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    mover = LedgeMover(cfg)

    # 222142 frames 35->36 (close to step) trigger ledge_hop_up on second frame; mid-jump 31 rejected.
    d222142 = json.loads((ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/trial.json").read_text())
    rows = {r["frame"]: r for r in d222142["rows"]}
    im31 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/31.jpg"))
    im35 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/35.jpg"))
    im36 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/36.jpg"))
    pipe.route.home = 606
    r31 = _base_row(x=711, left=326, right=776, feet=588, facing="left", action="left", reason="explore")
    assert not mover.step_idle(pipe, pipe.route, r31, im31, 1.4, masks, rock_cfg)
    r35 = _base_row(x=711, left=19, right=739, feet=606, facing="right", action="right", reason="explore")
    assert not mover.step_idle(pipe, pipe.route, r35, im35, 1.6, masks, rock_cfg)
    r36 = _base_row(x=711, left=406, right=753, feet=606, facing="right", action="right", reason="explore")
    assert mover.step_idle(pipe, pipe.route, r36, im36, 1.66, masks, rock_cfg)
    assert r36["action"] == "right" and r36["reason"] == "ledge_hop_up" and r36["travel"] is True

    # 221035 frames 213->214 (distance ~131-138 > up_takeoff_max_px=96) emit safe ledge_approach.
    pipe.route.phase = "combat"
    pipe.route.home = 606
    mover2 = LedgeMover(cfg)
    d221035 = json.loads((ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/trial.json").read_text())
    rows2 = {r["frame"]: r for r in d221035["rows"]}
    im213 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/213.jpg"))
    im214 = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/record_20261222_221035/214.jpg"))
    r213 = _base_row(**rows2[213]["platform"], facing="right", action="pause", reason="narrow_support")
    r214 = _base_row(**rows2[214]["platform"], facing="right", action="pause", reason="narrow_support")
    assert not mover2.step_idle(pipe, pipe.route, r213, im213, 9.14, masks, rock_cfg)
    assert mover2.step_idle(pipe, pipe.route, r214, im214, 9.18, masks, rock_cfg)
    assert r214["action"] == "right" and r214["reason"] == "ledge_approach" and r214["travel"] is True


def test_synthetic_up_and_down_steps_both_sides():
    cfg = _load_assassin_cfg()
    # Right UP step (60px)
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    hits = detect_ledges(img, dict(left=200, right=760, x=710, feet=602), (), None, cfg, sides=("right",))
    assert len(hits) == 1 and hits[0].kind == "up" and hits[0].side == "right" and hits[0].dy == -60

    # Left UP step (60px)
    img = _canvas()
    _draw_floor_block(img, 200, 560, 540)
    _draw_floor_block(img, 560, 1120, 600)
    hits = detect_ledges(img, dict(left=560, right=1120, x=610, feet=602), (), None, cfg, sides=("left",))
    assert len(hits) == 1 and hits[0].kind == "up" and hits[0].side == "left" and hits[0].dy == -60

    # Right DOWN step (60px connected wall)
    img = _canvas()
    _draw_floor_block(img, 200, 760, 540)
    _draw_floor_block(img, 760, 1120, 600)
    hits = detect_ledges(img, dict(left=200, right=760, x=710, feet=542), (), None, cfg, sides=("right",))
    assert len(hits) == 1 and hits[0].kind == "down" and hits[0].side == "right" and hits[0].dy == 60

    # Left DOWN step (52px connected wall)
    img = _canvas()
    _draw_floor_block(img, 220, 560, 592)
    _draw_floor_block(img, 560, 1120, 540)
    hits = detect_ledges(img, dict(left=560, right=1120, x=610, feet=542), (), None, cfg, sides=("left",))
    assert len(hits) == 1 and hits[0].kind == "down" and hits[0].side == "left" and hits[0].dy == 52


@pytest.mark.parametrize("case", [
    "deep_pit",
    "too_deep_drop",
    "floating_upper",
    "chasm_gap",
    "narrow_landing",
    "tall_wall_crack",
    "flat_mist",
    "hud_occluded",
    "screen_edge_clipped",
])
def test_negative_cases_never_trigger(case):
    cfg = _load_assassin_cfg()
    img = _canvas()
    ignore = ()
    ref = dict(left=200, right=760, x=710, feet=602)
    if case == "deep_pit":
        _draw_floor_block(img, 200, 760, 600)
    elif case == "too_deep_drop":
        _draw_floor_block(img, 200, 760, 540)
        _draw_floor_block(img, 760, 1120, 645)  # 105px > max_down_px (72)
        ref["feet"] = 542
    elif case == "floating_upper":
        _draw_floor_block(img, 200, 760, 600)
        _draw_floor_block(img, 760, 1120, 540, y_bot=560)  # air gap underneath!
    elif case == "chasm_gap":
        _draw_floor_block(img, 200, 740, 540)
        _draw_floor_block(img, 810, 1120, 600)  # 70px gap > max_edge_gap_px (24)
        ref.update(right=740, x=690, feet=542)
    elif case == "narrow_landing":
        _draw_floor_block(img, 200, 760, 600)
        _draw_floor_block(img, 760, 805, 540)  # 45px < min_landing_px (80)
    elif case == "tall_wall_crack":
        _draw_floor_block(img, 200, 760, 600)
        _draw_floor_block(img, 760, 1120, 440)  # 160px tall wall
        img[540:544, 760:1120] = LIP  # fake horizontal crack at dy=-60 inside tall wall
    elif case == "flat_mist":
        _draw_floor_block(img, 200, 1120, 600)
        img[584:600, 760:900] = (115, 115, 120)  # low-sat mist above uninterrupted flat floor
    elif case == "hud_occluded":
        _draw_floor_block(img, 200, 760, 600)
        _draw_floor_block(img, 760, 1120, 540)
        ignore = ((760, 520, 1120, 620),)
    elif case == "screen_edge_clipped":
        _draw_floor_block(img, 700, 1300, 600)
        _draw_floor_block(img, 1300, 1366, 540)  # clipped at right border (<80px visible)
        ref.update(left=700, right=1300, x=1255)
    assert detect_ledges(img, ref, ignore, None, cfg, sides=("right",)) == []


def test_small_connected_step_treated_as_same_layer():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 900, 600)
    _draw_floor_block(img, 580, 900, 574)  # 26px step, connected solid material
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    pipe.route.home = pipe.search.level = 600
    mover = LedgeMover(cfg)
    row = _base_row(x=640, left=580, right=900, feet=574)
    assert not mover.try_same_layer(pipe, pipe.route, row, img, (), None)
    assert mover.try_same_layer(pipe, pipe.route, row, img, (), None)
    assert row["ledge_same_layer"] is True and pipe.route.home == 574 and pipe.search.level == 574

    # Negative: unconnected floating small ledge must NOT be treated as same layer.
    air = _canvas()
    _draw_floor_block(air, 580, 900, 574, y_bot=584)
    assert not confirm_connected_small_step(air, row["platform"], 600, 574, (), None, cfg)


def test_mover_turn_first_single_hop_land_and_cooldown():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    pipe.route.home = 600
    mover = LedgeMover(cfg)

    # Facing left first -> turns via ledge_approach before jumping.
    r1 = _base_row(x=710, left=400, right=760, feet=602, facing="left")
    r2 = _base_row(x=710, left=400, right=760, feet=602, facing="left")
    assert not mover.step_idle(pipe, pipe.route, r1, img, 1.0, (), None)
    assert mover.step_idle(pipe, pipe.route, r2, img, 1.05, (), None)
    assert r2["action"] == "right" and r2["reason"] == "ledge_approach"

    # Now facing right -> emits ledge_hop_up once.
    r3 = _base_row(x=710, left=400, right=760, feet=602, facing="right")
    assert mover.step_idle(pipe, pipe.route, r3, img, 1.1, (), None)
    assert r3["reason"] == "ledge_hop_up" and r3["phase"] == "ledge" and pipe.route.phase == "ledge"
    assert r3["valid_until"] == pytest.approx(1.1 + pipe.policy.cfg.grace)

    # Waiting phase never emits a second jump.
    w1 = _base_row(x=740, left=400, right=760, feet=580, facing="right")
    mover.step_active(pipe, pipe.route, w1, 1.2)
    assert w1["action"] == "pause" and w1["reason"] == "await_ledge"

    for t in (1.3, 1.35):
        still_near = _base_row(x=710, left=400, right=760, feet=542)
        mover.step_active(pipe, pipe.route, still_near, t)
        assert still_near["reason"] == "await_ledge" and mover.successes == 0

    # Two stable frames on landing adopt new floor and continue right.
    l1 = _base_row(x=810, left=760, right=1120, feet=542, facing="right")
    l2 = _base_row(x=815, left=760, right=1120, feet=542, facing="right")
    mover.step_active(pipe, pipe.route, l1, 1.5)
    assert pipe.route.phase == "ledge"
    mover.step_active(pipe, pipe.route, l2, 1.55)
    assert l2["reason"] == "ledge_landed" and pipe.route.phase == "combat"
    assert pipe.route.home == 542 and pipe.search.direction == "right"
    assert mover.stats() == dict(attempts=1, successes=1, aborts=0)

    # Cooldown prevents immediate re-hop on the same moment.
    again = _base_row(x=815, left=760, right=1120, feet=542, facing="right")
    assert not mover.step_idle(pipe, pipe.route, again, img, 1.6, (), None)


def test_mover_no_cross_timeout_and_rope_abort_backoff():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    pipe.route.home = 600
    mover = LedgeMover(cfg)
    for t in (1.0, 1.05):
        r = _base_row(x=710, left=400, right=760, feet=602, facing="right")
        mover.step_idle(pipe, pipe.route, r, img, t, (), None)
    assert pipe.route.phase == "ledge"

    # Still on origin floor past fail_detect_sec -> abort + backoff.
    still = _base_row(x=710, left=400, right=760, feet=602, facing="right")
    mover.step_active(pipe, pipe.route, still, 1.05 + cfg["fail_detect_sec"] + 0.05)
    assert still["reason"] == "ledge_no_cross" and pipe.route.phase == "combat"
    assert mover.aborts == 1
    # Backoff blocks immediate retry.
    for t in (2.2, 2.25):
        r = _base_row(x=710, left=400, right=760, feet=602, facing="right")
        assert not mover.step_idle(pipe, pipe.route, r, img, t, (), None)

    # After retry_sec, caught rope ("back") aborts cleanly back to combat.
    t0 = 2.0 + cfg["retry_sec"] + 0.5
    for t in (t0, t0 + 0.05):
        r = _base_row(x=710, left=400, right=760, feet=602, facing="right")
        mover.step_idle(pipe, pipe.route, r, img, t, (), None)
    assert pipe.route.phase == "ledge"
    back = _base_row(x=755, left=700, right=760, feet=560, facing="back")
    mover.step_active(pipe, pipe.route, back, t0 + 0.2)
    assert back["reason"] == "ledge_caught_rope" and pipe.route.phase == "combat"


@pytest.mark.parametrize("override", [
    dict(action="attack", reason="direct", eligible=True),
    dict(action="attack", reason="local_attack", eligible=True),
    dict(action="wait", reason="cooldown"),
    dict(action="pause", reason="late_scan"),
    dict(action="pause", reason="warning_startup"),
    dict(supply="potion_hp"),
    dict(hungry=True),
    dict(head_only=True),
    dict(position=None),
    dict(camera=dict(view="uncertain")),
])
def test_combat_supply_and_safety_states_are_never_overridden(override):
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    pipe.route.home = 600
    mover = LedgeMover(cfg)
    for t in (1.0, 1.05):
        row = _base_row(x=710, left=400, right=760, feet=602, **override)
        assert not mover.step_idle(pipe, pipe.route, row, img, t, (), None)


def test_executor_uses_jump_binding_safety_guards_and_supply_priority():
    pipe, ex, keys = _make_pipe_and_actor(floor_strategy="same")
    jump_key = ex.travel["jump"]
    assert jump_key == "alt"

    # Releases any held movement key and presses [right, alt] with bounded up_hold_sec.
    ex.held = "right"
    ex.press_row = {}
    hop = _base_row(
        x=710, left=400, right=760, feet=602, action="right", reason="ledge_hop_up",
        side="right", travel=True, phase="ledge", time=0.0, valid_until=0.24,
    )
    ex.latest = hop
    ex.clock.return_value = 0.0
    assert ex.apply(hop, 0.0, 90.0) == "right"
    assert keys.mock_calls == [
        call.key_up("right"),
        call.key_down("right"),
        call.key_down(jump_key),
        call.key_up(jump_key),
        call.key_up("right"),
    ]
    ex.cancel.wait.assert_called_with(ex.ledge_options["up_hold_sec"])

    # await_ledge does NOT cancel an active ledge hop; supply/pause/camera_recovery DO cancel.
    keys.reset_mock()
    ex.cancel.clear()
    ex.active = "right"
    ex.processing = hop
    ex.publish(dict(phase="ledge", reason="await_ledge", action="pause", side=None, time=0.05), Mock())
    assert not ex.cancel.is_set()
    ex.publish(dict(phase="ledge", reason="await_ledge", action="pause", side=None, supply="potion_hp", time=0.06), Mock())
    assert ex.cancel.is_set()

    # Supply preempts ledge_hop immediately.
    ex.active = None
    keys.reset_mock()
    urgent = dict(hop, supply="potion_hp", time=0.1, valid_until=0.34)
    ex.latest = urgent
    ex.clock.return_value = 0.1
    assert ex.apply(urgent, 0.1, 55.0) == "potion_hp"
    keys.key_down.assert_called_once_with(ex.supply_keys["potion_hp"])

    # Expired frame is discarded without pressing jump.
    keys.reset_mock()
    stale = dict(hop, time=0.2, valid_until=0.44)
    ex.latest = stale
    ex.clock.return_value = 0.6  # > grace (0.24)
    assert ex.apply(stale, 0.2, 90.0) == "discarded"
    assert not keys.mock_calls

    # Focus loss halts and releases all keys.
    keys.reset_mock()
    ex.guard = lambda: "focus"
    ex.clock.return_value = 0.61
    ex.latest = dict(hop, time=0.61, valid_until=0.85)
    assert ex.apply(ex.latest, 0.61, 90.0) == "focus"
    keys.release_all.assert_called_once()


@pytest.mark.parametrize("right,expected", [(80, True), (55, False)])
def test_bounded_interior_step_confirmation_survives_sweep_reversal(right, expected):
    from src.decision.patrol_bounds import Bounds
    from src.decision.bounded_patrol import BoundedPatrol
    from tools.patrol_setup import settings
    from types import SimpleNamespace
    pipe, _, _ = _make_pipe_and_actor()
    profile = resolve(yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text()),
                      "assassin", "assassin_main", attack_key="jump+a")
    m = LedgeMover(_load_assassin_cfg())
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    sample = SimpleNamespace(xy=(50, 86))
    reader = Mock()
    reader.read.return_value = sample
    reader.same_map.return_value = True
    b = pipe.patrol_bounds = BoundedPatrol(reader, sample, Bounds(20, right, 86, 2), settings(profile, "same"))
    for i, side in enumerate(("right", "left")):
        row = _base_row(left=200, right=760, x=710, feet=602, action=side, reason="explore")
        at = 1. + i * .06
        b.prepare(pipe, row, img, at)
        m.step_idle(pipe, pipe.route, row, img, at, (), None)
        b.enforce(pipe, row, at)
        if not i and not expected:
            assert row["patrol_ledge_rejected"] == "landing_outside"
    assert (row["reason"] == "ledge_hop_up") is expected
