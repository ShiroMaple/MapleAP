"""Offline regressions for optional bounded rock-step detection and false woodpile/slope rejection."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.bounded_patrol import BoundedPatrol
from src.decision.ledge_move import LedgeMover, detect_ledges, ledge_settings
from src.decision.loadout import resolve
from src.decision.patrol_bounds import Bounds
from src.decision.v09 import ROOT, command
from tests.test_ledge_move import _load_assassin_cfg, _load_real_masks_and_rock, _make_pipe_and_actor
from tools.patrol_setup import settings as pb_settings

REC_032132 = ROOT / "tests/fixtures/recordings_assassin/record_20261223_032132"
POSITIVE_FRAMES = (926, 927, 929, 930, 931, 933)
FALSE_LEFT_WOODPILE_FRAMES = (1768, 1769, 1776, 1777, 1779, 1781, 1808)
EXTRA_FALSE_LEFT_FRAMES = (221, 522, 926, 1713, 1915, 2919)

# Warm rock palette in BGR matching mscw_classic rock_path hue [8, 20].
SYN_SKY = (225, 226, 228)       # low-sat bright cloud/fog
SYN_ROCK_BODY = (78, 136, 196)  # shadowed orange rock
SYN_ROCK_TOP = (128, 182, 232)  # sunlit sandy rock
SYN_ROCK_LIP = (182, 214, 244)  # bright sunlit rock surface (low luma contrast vs sky!)
SYN_WOOD_TOP = (114, 159, 175)  # olive-tan wood log top (hue ~22, off rock hue)
SYN_WOOD_BODY = (63, 116, 149)  # lower log face
SYN_ROPE = (40, 62, 92)


def _load_032132():
    data = json.loads((REC_032132 / "trial.json").read_text())
    return data, {r["frame"]: r for r in data["rows"]}


def _make_bounded_pipe(bounds: Bounds, xy=(82.5, 103.5)):
    pipe, _, _ = _make_pipe_and_actor(floor_strategy="same")
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a")
    sample = SimpleNamespace(xy=xy)
    reader = Mock()
    reader.read.return_value = sample
    reader.same_map.return_value = True
    pipe.patrol_bounds = BoundedPatrol(reader, sample, bounds, pb_settings(profile, "same"))
    return pipe, reader, sample


def _row_from_record(src: dict, **extra) -> dict:
    ref = dict(src["platform"])
    row = dict(
        phase="combat",
        position=tuple(src["position"]),
        facing=src["facing"],
        platform=ref,
        camera=dict(view=src["camera"]["view"]),
        **command(src["action"], src["reason"], src.get("side")),
    )
    row.update(extra)
    return row


def _syn_rock_canvas():
    return np.full((796, 1366, 3), SYN_SKY, dtype=np.uint8)


def _draw_sunlit_rock(img, x0, x1, y_fn, y_bot=740):
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    for x in range(x0, x1):
        yt = int(round(y_fn(x)))
        yt = max(0, min(img.shape[0] - 1, yt))
        img[yt:min(y_bot, yt + 3), x] = SYN_ROCK_LIP
        img[min(y_bot, yt + 3):min(y_bot, yt + 14), x] = SYN_ROCK_TOP
        img[min(y_bot, yt + 14):y_bot, x] = SYN_ROCK_BODY


def _draw_tilted_rock_step_scene(*, rope=True, floating=False, chasm=False, wall_crack=False, narrow=False):
    img = _syn_rock_canvas()
    # Current floor at y=574 up to x=845 (or shortened for chasm).
    floor_end = 810 if chasm else 846
    _draw_sunlit_rock(img, 200, floor_end, lambda _x: 574)
    if wall_crack:
        # Tall rock cliff rising to y=430 above the fake step line at y=532.
        _draw_sunlit_rock(img, 872, 1050, lambda _x: 430)
        img[532:535, 872:1050] = SYN_ROCK_LIP
        return img
    step_end = 922 if narrow else 1040
    y_bot = 548 if floating else 740
    if not floating and not chasm:
        # Steep rock riser connecting y=574 at x=845 to y=533 at x=872 (slope ~1.5).
        _draw_sunlit_rock(img, 845, 873, lambda x: 574 - (x - 845) * (41 / 27), y_bot=740)
    # Slightly tilted upper plateau (y=533 -> 526 across ~168px, slope ~-0.04).
    _draw_sunlit_rock(img, 872, step_end, lambda x: 533 - (x - 872) * 0.04, y_bot=y_bot)
    if rope and not narrow:
        img[510:640, 962:971] = SYN_ROPE
    return img


def test_config_validation_and_optional_opt_in():
    cfg = _load_assassin_cfg()
    assert cfg["bounded_rock_step"]["enabled"] is True
    assert ledge_settings({"ledge_move": {**cfg, "bounded_rock_step": {"enabled": False}}})["bounded_rock_step"] == {"enabled": False}
    magician = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/magician.yaml").read_text())
    assert ledge_settings(magician) is None
    with pytest.raises(ValueError, match="bounded_rock_step"):
        ledge_settings({"ledge_move": {**cfg, "bounded_rock_step": {"enabled": True, "top_sat_min": 300}}})
    with pytest.raises(ValueError, match="bounded_rock_step"):
        ledge_settings({"ledge_move": {**cfg, "bounded_rock_step": "invalid"}})


@pytest.mark.skipif(not (REC_032132 / "trial.json").exists(), reason="local recording 032132 unavailable")
def test_real_032132_right_step_detected_only_with_bounded_rule():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    _, rows = _load_032132()

    for fno in POSITIVE_FRAMES:
        frame = cv2.imread(str(REC_032132 / f"{fno}.jpg"))
        assert frame is not None
        ref = rows[fno]["platform"]
        # Legacy default stays untouched.
        assert detect_ledges(frame, ref, masks, rock_cfg, cfg, sides=("right",)) == []
        cands = detect_ledges(frame, ref, masks, rock_cfg, cfg, sides=("right", "left"), bounded_rock_step=True)
        assert len(cands) == 1, f"frame {fno}: {cands}"
        c = cands[0]
        assert (c.side, c.kind, c.floor_connected) == ("right", "up", True)
        assert -48 <= c.dy <= -38
        assert c.landing_width >= cfg["min_landing_px"]
        assert 0 <= c.distance <= cfg["approach_max_px"]
        assert c.takeoff_max_px == cfg["tall_up_takeoff_px"]


@pytest.mark.skipif(not (REC_032132 / "trial.json").exists(), reason="local recording 032132 unavailable")
@pytest.mark.parametrize("pair", [(926, 927), (929, 930), (930, 931)])
def test_real_032132_two_frame_confirmation_approaches_right(pair):
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    data, rows = _load_032132()
    pb = data["patrol_bounds"]["bounds"]
    bounds = Bounds(pb["left"], pb["right"], pb["y"], pb["tolerance"])
    pipe, reader, sample = _make_bounded_pipe(bounds)
    pipe.route.home = 574
    mover = LedgeMover(cfg)

    f1, f2 = pair
    for idx, fno in enumerate((f1, f2)):
        src = rows[fno]
        at = float(src["time"]) - float(data["start"])
        frame = cv2.imread(str(REC_032132 / f"{fno}.jpg"))
        xy = tuple(src["patrol_bounds"]["xy"])
        sample.xy = xy
        reader.read.return_value = sample
        row = _row_from_record(src)
        pipe.patrol_bounds.prepare(pipe, row, frame, at)
        moved = mover.step_idle(pipe, pipe.route, row, frame, at, masks, rock_cfg)
        pipe.patrol_bounds.enforce(pipe, row, at)
        if idx == 0:
            assert moved is False
            assert mover.pending is not None and mover.pending[1] == "right"
            assert row["ledge_candidate"]["side"] == "right"
        else:
            assert moved is True
            assert row["action"] == "right" and row["reason"] == "ledge_approach"
            assert row["travel"] is True
            assert row["ledge_candidate"]["takeoff_max"] == cfg["tall_up_takeoff_px"]


@pytest.mark.skipif(not (REC_032132 / "trial.json").exists(), reason="local recording 032132 unavailable")
def test_real_032132_bounds_rejection_and_unbounded_opt_out():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    data, rows = _load_032132()
    start = float(data["start"])

    # Tight right bound leaves < min_landing_px inside limits -> rejected cleanly.
    pipe_tight, reader, sample = _make_bounded_pipe(Bounds(41.5, 92.0, 103.5, 2.0))
    pipe_tight.route.home = 574
    mover = LedgeMover(cfg)
    for fno in (926, 927):
        src = rows[fno]
        at = float(src["time"]) - start
        frame = cv2.imread(str(REC_032132 / f"{fno}.jpg"))
        sample.xy = tuple(src["patrol_bounds"]["xy"])
        reader.read.return_value = sample
        row = _row_from_record(src)
        pipe_tight.patrol_bounds.prepare(pipe_tight, row, frame, at)
        assert not mover.step_idle(pipe_tight, pipe_tight.route, row, frame, at, masks, rock_cfg)
        assert row["patrol_ledge_rejected"] == "landing_outside"

    # near_right minimap state disallows right -> never selects right step.
    pipe_near, reader2, sample2 = _make_bounded_pipe(Bounds(41.5, 83.5, 103.5, 2.0))
    pipe_near.route.home = 574
    mover_near = LedgeMover(cfg)
    src = rows[926]
    at926 = float(src["time"]) - start
    frame = cv2.imread(str(REC_032132 / "926.jpg"))
    sample2.xy = tuple(src["patrol_bounds"]["xy"])
    reader2.read.return_value = sample2
    row = _row_from_record(src)
    pipe_near.patrol_bounds.prepare(pipe_near, row, frame, at926)
    assert not mover_near.step_idle(pipe_near, pipe_near.route, row, frame, at926, masks, rock_cfg)
    assert "right" not in row["patrol_bounds"]["allowed"]
    assert mover_near.pending is None

    # Without patrol_bounds on row, bounded_rock_step stays inactive.
    pipe_unb, _, _ = _make_pipe_and_actor(floor_strategy="same")
    pipe_unb.route.home = 574
    mover_unb = LedgeMover(cfg)
    row_unb = _row_from_record(rows[926])
    mover_unb.step_idle(pipe_unb, pipe_unb.route, row_unb, frame, at926, masks, rock_cfg)
    assert mover_unb.pending is None or mover_unb.pending[1] != "right"


@pytest.mark.skipif(not (REC_032132 / "trial.json").exists(), reason="local recording 032132 unavailable")
def test_real_032132_woodpile_and_gentle_slopes_never_trigger():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    data, rows = _load_032132()

    for fno in (*FALSE_LEFT_WOODPILE_FRAMES, *EXTRA_FALSE_LEFT_FRAMES):
        src = rows[fno]
        ref = src.get("platform")
        if not ref:
            continue
        frame = cv2.imread(str(REC_032132 / f"{fno}.jpg"))
        assert frame is not None
        assert detect_ledges(frame, ref, masks, rock_cfg, cfg, sides=("left",), bounded_rock_step=True) == [], f"frame {fno}"

    pb = data["patrol_bounds"]["bounds"]
    pipe, reader, sample = _make_bounded_pipe(Bounds(pb["left"], pb["right"], pb["y"], pb["tolerance"]))
    pipe.route.home = 574
    mover = LedgeMover(cfg)
    for fno in FALSE_LEFT_WOODPILE_FRAMES:
        src = rows[fno]
        if not src.get("platform"):
            continue
        at = float(src["time"]) - float(data["start"])
        frame = cv2.imread(str(REC_032132 / f"{fno}.jpg"))
        sample.xy = tuple(src["patrol_bounds"]["xy"])
        reader.read.return_value = sample
        row = _row_from_record(src, action="pause", reason="narrow_support")
        pipe.patrol_bounds.prepare(pipe, row, frame, at)
        assert not mover.step_idle(pipe, pipe.route, row, frame, at, masks, rock_cfg)
        assert row["reason"] not in ("ledge_hop_up", "ledge_approach")


@pytest.mark.skipif(not all((ROOT / "tests/fixtures/recordings_assassin" / name).exists() for name in (
    "record_20261222_221035/231.jpg", "record_20261222_221035/907.jpg",
    "record_20261222_222142/35.jpg", "record_20261222_222142/36.jpg",
    "record_20261222_222142/131.jpg", "record_20261222_222142/627.jpg",
    "record_20261222_201529/41.jpg", "norecord_20261222_222044/final.jpg",
)), reason="local legacy recordings unavailable")
def test_preserves_legacy_real_positives_and_mist_negatives():
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()

    final_img = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin/norecord_20261222_222044/final.jpg"))
    c = detect_ledges(final_img, dict(left=421, right=821, x=738, feet=606), masks, rock_cfg, cfg, bounded_rock_step=True)
    assert len(c) == 1 and (c[0].side, c[0].kind) == ("right", "up") and -64 <= c[0].dy <= -55

    for rel, fno, expect_hit in [
        ("record_20261222_221035", 231, True),
        ("record_20261222_221035", 907, False),
        ("record_20261222_222142", 35, True),
        ("record_20261222_222142", 36, True),
        ("record_20261222_222142", 131, False),
        ("record_20261222_222142", 627, False),
        ("record_20261222_201529", 41, False),
    ]:
        rows = {r["frame"]: r for r in json.loads((ROOT / "tests/fixtures/recordings_assassin" / rel / "trial.json").read_text())["rows"]}
        im = cv2.imread(str(ROOT / "tests/fixtures/recordings_assassin" / rel / f"{fno}.jpg"))
        hits = detect_ledges(im, rows[fno]["platform"], masks, rock_cfg, cfg, bounded_rock_step=True)
        if expect_hit:
            assert len(hits) == 1 and (hits[0].side, hits[0].kind) == ("right", "up") and -64 <= hits[0].dy <= -55
        else:
            assert hits == [], f"{rel}/{fno}: {hits}"


def test_synthetic_tilted_rock_step_and_negative_cases():
    cfg = _load_assassin_cfg()
    _, rock_cfg = _load_real_masks_and_rock()
    ref = dict(left=200, right=860, x=740, feet=574)

    # Positive: sunlit tilted rock step with bright low-sat sky and narrow rope occlusion.
    pos = _draw_tilted_rock_step_scene(rope=True)
    assert detect_ledges(pos, ref, (), rock_cfg, cfg, sides=("right",), bounded_rock_step=False) == []
    hits = detect_ledges(pos, ref, (), rock_cfg, cfg, sides=("right",), bounded_rock_step=True)
    assert len(hits) == 1
    assert (hits[0].side, hits[0].kind, hits[0].floor_connected) == ("right", "up", True)
    assert -46 <= hits[0].dy <= -36 and hits[0].landing_width >= cfg["min_landing_px"]
    assert hits[0].takeoff_max_px == cfg["tall_up_takeoff_px"]

    # Negative: deep cliff drop (no upper landing).
    cliff = _syn_rock_canvas()
    _draw_sunlit_rock(cliff, 200, 840, lambda _x: 574)
    assert detect_ledges(cliff, ref, (), rock_cfg, cfg, sides=("right",), bounded_rock_step=True) == []

    # Negative: floating slab, chasm gap, tall wall crack, narrow landing.
    for kw in (dict(floating=True), dict(chasm=True), dict(wall_crack=True), dict(narrow=True)):
        bad = _draw_tilted_rock_step_scene(**kw)
        assert detect_ledges(bad, ref, (), rock_cfg, cfg, sides=("right",), bounded_rock_step=True) == [], kw

    # Negative: continuous gentle rock slope (no steep riser).
    slope_img = _syn_rock_canvas()
    _draw_sunlit_rock(slope_img, 200, 1100, lambda x: 574 - (x - 200) * 0.05)
    assert detect_ledges(slope_img, dict(left=200, right=900, x=740, feet=547), (), rock_cfg, cfg, bounded_rock_step=True) == []

    # Negative: off-hue woodpile sitting on top of a continuous gentle rock slope.
    wood_img = _syn_rock_canvas()
    _draw_sunlit_rock(wood_img, 200, 900, lambda x: 574 + (620 - x) * 0.04)
    wood_img[558:563, 430:530] = SYN_WOOD_TOP
    wood_img[563:574, 430:530] = SYN_WOOD_BODY
    assert detect_ledges(wood_img, dict(left=480, right=800, x=620, feet=574), (), rock_cfg, cfg, sides=("left",), bounded_rock_step=True) == []


def test_takeoff_margin_turn_first_and_combat_priority_preserved():
    cfg = _load_assassin_cfg()
    _, rock_cfg = _load_real_masks_and_rock()
    img = _draw_tilted_rock_step_scene(rope=True)
    pipe, reader, sample = _make_bounded_pipe(Bounds(20.0, 120.0, 100.0, 2.0), xy=(70.0, 100.0))
    pipe.route.home = 574
    mover = LedgeMover(cfg)

    def _row(x, facing="right", **extra):
        row = dict(
            phase="combat",
            position=(x, 584),
            facing=facing,
            platform=dict(left=200, right=860, x=x, feet=574),
            camera=dict(view="stable"),
            **command("pause", "narrow_support"),
        )
        row.update(extra)
        return row

    # Combat / supply / uncertain camera states never overridden.
    for override in (
        dict(action="attack", reason="direct", eligible=True),
        dict(supply="potion_hp"),
        dict(hungry=True),
        dict(camera=dict(view="uncertain")),
        dict(facing="back"),
    ):
        for t in (1.0, 1.05):
            r = _row(825, **override)
            sample.xy = (70.0, 100.0)
            reader.read.return_value = sample
            pipe.patrol_bounds.prepare(pipe, r, img, t)
            assert not mover.step_idle(pipe, pipe.route, r, img, t, (), rock_cfg)

    # Distance ~72px (> tall_up_takeoff_px=56, < up_takeoff_max_px=96) still approaches, not premature hop.
    for t in (1.1, 1.15):
        r = _row(800, facing="left")
        pipe.patrol_bounds.prepare(pipe, r, img, t)
        moved = mover.step_idle(pipe, pipe.route, r, img, t, (), rock_cfg)
    assert moved is True and r["action"] == "right" and r["reason"] == "ledge_approach"

    # Once facing right and within tall_up_takeoff_px (distance ~47px <= 56px), hops once with valid_until.
    r_hop = _row(825, facing="right")
    pipe.patrol_bounds.prepare(pipe, r_hop, img, 1.20)
    assert mover.step_idle(pipe, pipe.route, r_hop, img, 1.20, (), rock_cfg)
    assert r_hop["action"] == "right" and r_hop["reason"] == "ledge_hop_up"
    assert r_hop["phase"] == "ledge" and r_hop["valid_until"] == pytest.approx(1.20 + pipe.policy.cfg.grace)
