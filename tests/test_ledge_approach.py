"""Offline regressions for ledge_approach direction lock, false edge_reached undo, and safe yield."""
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.ledge_move import LedgeMover, detect_ledges, ledge_settings
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from tools import trial_v14

SKY = (35, 30, 28)
BODY = (65, 110, 150)
LIP = (145, 200, 240)
WALL_CRACK = (38, 66, 95)
RECORD_DIR = ROOT / "tests/fixtures/recordings_assassin/record_20261222_230303"


def _load_assassin_cfg():
    job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())
    return ledge_settings(job)


def _load_real_masks_and_rock():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    v09 = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
    masks = (*base["vision"]["detection"]["motion"]["ignore_rects"], *v09["ramp_support"]["occlusions"])
    return masks, v09["rock_path"]


def _make_pipe():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)
    pipe_cls, _, _ = trial_v14.variant()
    pipe = pipe_cls(profile, (500, 610), Mock(waiting=False), executing=False, floor_strategy="same")
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    pipe.route.until = 120.0
    pipe.route.home = 600
    pipe.route.deadline = 120.0
    return pipe


def _canvas():
    return np.full((796, 1366, 3), SKY, dtype=np.uint8)


def _draw_floor_block(img, x0, x1, y_top, y_bot=740):
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y_top, y_bot = max(0, y_top), min(img.shape[0], y_bot)
    img[y_top:y_bot, x0:x1] = BODY
    for x in range(x0, x1, 14):
        img[y_top + 4:y_bot, x:min(x1, x + 2)] = WALL_CRACK
    img[y_top:min(y_bot, y_top + 4), x0:x1] = LIP


def _base_row(x=700, left=400, right=760, feet=602, facing="right", action="pause", reason="edge_guard", **extra):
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


def _empty_scan(_ref):
    return []


def _step_search_and_ledge(pipe, mover, row, frame, at, masks, rock_cfg):
    pipe.search.step(row, at, pipe.scene.offset, _empty_scan)
    return mover.step_idle(pipe, pipe.route, row, frame, at, masks, rock_cfg)


def _load_seq_rows(start_f, end_f):
    data = json.loads((RECORD_DIR / "trial.json").read_text())
    return [r for r in data["rows"] if start_f <= r["frame"] <= end_f]


@pytest.mark.skipif(not (RECORD_DIR / "trial.json").exists() or not (RECORD_DIR / "321.jpg").exists(), reason="local patrol recording unavailable")
@pytest.mark.parametrize("seq,hop_frame,approach_frames,pruned_after_hop", [
    ((321, 329), 327, (323, 324, 325), (328,)),
    ((431, 443), 439, (433, 435, 436, 438), (442,)),
])
def test_real_recording_keeps_detecting_and_reaches_takeoff_without_false_turn(
    seq, hop_frame, approach_frames, pruned_after_hop
):
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()
    rows = _load_seq_rows(seq[0], seq[1])
    assert rows
    assert all(fno > hop_frame for fno in pruned_after_hop)

    # Confirm all retained recording frames (including post-hop 329/443) remain detectable.
    # Only the explicitly pruned post-hop frames (328, 442) may be absent; every frame
    # up to and including hop_frame is required and still fails if missing.
    images = {}
    required_frames = set()
    for r in rows:
        fno = r["frame"]
        path = RECORD_DIR / f"{fno}.jpg"
        if fno in pruned_after_hop and not path.exists():
            continue
        required_frames.add(fno)
        im = cv2.imread(str(path))
        assert im is not None, f"Missing required recording frame {path}"
        images[fno] = im
        hits = detect_ledges(im, r["platform"], masks, rock_cfg, cfg, sides=("right",))
        assert len(hits) == 1
        assert (hits[0].side, hits[0].kind, hits[0].floor_connected) == ("right", "up", True)
        assert -64 <= hits[0].dy <= -55
    assert hop_frame in required_frames
    assert {r["frame"] for r in rows if r["frame"] <= hop_frame} <= images.keys()
    assert set(approach_frames) <= images.keys()
    assert seq[1] in images

    # Replay through HorizontalPatrol.step -> LedgeMover.step_idle up to takeoff.
    pipe = _make_pipe()
    pipe.route.home = 606
    pipe.search.level = 606
    pipe.search.direction = "right"
    mover = LedgeMover(cfg)

    dx = 0.0
    first_dx_delta = rows[0]["camera"]["delta"][0]
    results = {}
    for idx, src in enumerate(rows):
        if idx > 0:
            dx += float(src["camera"]["delta"][0])
        else:
            dx = float(first_dx_delta)
        pipe.scene.offset = (dx, 0.0)
        im = images[src["frame"]]
        row = _base_row(
            x=src["platform"]["x"],
            left=src["platform"]["left"],
            right=src["platform"]["right"],
            feet=src["platform"]["feet"],
            facing=src["facing"],
            action="wait",
            reason="empty",
            camera=dict(view=src["camera"]["view"]),
        )
        moved = _step_search_and_ledge(pipe, mover, row, im, float(src["time"]), masks, rock_cfg)
        results[src["frame"]] = (moved, row, pipe.search.direction, pipe.search.edge_frames, set(pipe.search.visited))
        if src["frame"] == hop_frame:
            break

    assert results[seq[0]][0] is False
    assert results[seq[0]][1]["reason"] == "explore"
    for fno in approach_frames:
        moved, row, sdir, eframes, visited = results[fno]
        assert moved is True
        assert row["action"] == "right" and row["reason"] == "ledge_approach"
        assert sdir == "right" and eframes == 0
        assert "edge_reached" not in row and "right" not in visited

    moved, hop_row, _, _, visited = results[hop_frame]
    assert moved is True
    assert hop_row["action"] == "right" and hop_row["reason"] == "ledge_hop_up"
    assert hop_row["phase"] == "ledge" and pipe.route.phase == "ledge"
    assert "edge_reached" not in hop_row and "right" not in visited


def test_false_edge_reached_revoked_only_with_confirmed_evidence():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)

    # Single unconfirmed hit must NOT lock direction or revoke edge_reached/visited.
    pipe = _make_pipe()
    mover = LedgeMover(cfg)
    pipe.search.direction = "left"
    pipe.search.edge_frames = 0
    pipe.search.visited = {"left", "right"}
    pipe.search.rest_until = 19.0
    r1 = _base_row(x=630, left=400, right=760, feet=602, facing="right", edge_reached="right")
    assert not mover.step_idle(pipe, pipe.route, r1, img, 1.0, (), None)
    assert pipe.search.direction == "left"
    assert r1["edge_reached"] == "right"
    assert pipe.search.visited == {"left", "right"}
    assert pipe.search.rest_until == 19.0

    # Second consecutive same-ledge hit confirms -> locks right, resets edge_frames, undoes false turnaround.
    pipe.search.edge_frames = 2
    r2 = _base_row(x=640, left=400, right=760, feet=602, facing="right", edge_reached="right")
    assert mover.step_idle(pipe, pipe.route, r2, img, 1.06, (), None)
    assert r2["action"] == "right" and r2["reason"] == "ledge_approach"
    assert pipe.search.direction == "right"
    assert pipe.search.edge_frames == 0
    assert "edge_reached" not in r2
    assert pipe.search.visited == {"left"}
    assert pipe.search.rest_until is None

    # Advancing into takeoff window jumps and also clears any same-frame false edge_reached.
    r3 = _base_row(x=690, left=400, right=760, feet=602, facing="right", edge_reached="right")
    pipe.search.visited.add("right")
    pipe.search.rest_until = 20.0
    assert mover.step_idle(pipe, pipe.route, r3, img, 1.12, (), None)
    assert r3["action"] == "right" and r3["reason"] == "ledge_hop_up"
    assert "edge_reached" not in r3
    assert "right" not in pipe.search.visited
    assert pipe.search.rest_until is None


def test_narrow_platform_keeps_pending_side_when_both_edges_in_probe():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 460, 540)   # left UP step
    _draw_floor_block(img, 460, 820, 600)   # current narrow floor (width 360)
    _draw_floor_block(img, 820, 1180, 540)  # right UP step
    pipe = _make_pipe()
    mover = LedgeMover(cfg)
    pipe.search.direction = "right"

    # Frame 1 confirms vote 1 on right ledge.
    r1 = _base_row(x=640, left=460, right=820, feet=602, facing="right", action="wait", reason="empty")
    assert not mover.step_idle(pipe, pipe.route, r1, img, 1.0, (), None)
    assert mover.pending is not None and mover.pending[1] == "right"

    # Frame 2 flips search.direction to left via edge_reached="right", while left is also <= probe_px.
    pipe.search.direction = "left"
    pipe.search.visited = {"right"}
    r2 = _base_row(x=650, left=460, right=820, feet=602, facing="right", edge_reached="right")
    assert mover.step_idle(pipe, pipe.route, r2, img, 1.06, (), None)
    assert r2["action"] == "right" and r2["reason"] == "ledge_approach"
    assert pipe.search.direction == "right" and "edge_reached" not in r2 and not pipe.search.visited


def test_yields_when_evidence_vanishes_without_locking():
    cfg = _load_assassin_cfg()
    ledge_img = _canvas()
    _draw_floor_block(ledge_img, 200, 760, 600)
    _draw_floor_block(ledge_img, 760, 1120, 540)
    flat_img = _canvas()
    _draw_floor_block(flat_img, 200, 1120, 600)

    pipe = _make_pipe()
    pipe.search.direction = "right"
    mover = LedgeMover(cfg)

    for t, x in ((1.0, 630), (1.06, 640)):
        r = _base_row(x=x, left=400, right=760, feet=602, facing="right", action="wait", reason="empty")
        _step_search_and_ledge(pipe, mover, r, ledge_img, t, (), None)
    assert pipe.search.direction == "right" and pipe.search.edge_frames == 0

    # Once ledge evidence disappears, edge_frames must accumulate normally and flip to left.
    rows = []
    for t in (1.12, 1.18, 1.24):
        r = _base_row(x=640, left=400, right=760, feet=602, facing="right", action="wait", reason="empty")
        moved = _step_search_and_ledge(pipe, mover, r, flat_img, t, (), None)
        assert moved is False
        assert mover.pending is None and mover.approach_sig is None
        rows.append(r)

    assert rows[-1]["edge_reached"] == "right"
    assert pipe.search.direction == "left"
    assert "right" in pipe.search.visited


def test_approach_stall_and_total_timeout_release_lock_and_backoff():
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)

    # Case 1: stuck at constant distance > takeoff_max past fail_detect_sec.
    pipe = _make_pipe()
    pipe.search.direction = "right"
    mover = LedgeMover(cfg)
    for t in (1.0, 1.05):
        r = _base_row(x=630, left=400, right=760, feet=602, facing="right")
        _step_search_and_ledge(pipe, mover, r, img, t, (), None)
    assert r["reason"] == "ledge_approach" and pipe.search.edge_frames == 0

    stall_t = 1.05 + cfg["fail_detect_sec"] + 0.02
    r_stall = _base_row(x=630, left=400, right=760, feet=602, facing="right")
    assert not mover.step_idle(pipe, pipe.route, r_stall, img, stall_t, (), None)
    assert r_stall["reason"] == "edge_guard"
    assert mover.pending is None and mover.approach_sig is None

    # Backoff prevents immediate re-lock so patrol can flip away cleanly.
    for dt in (0.05, 0.10, 0.15):
        r_after = _base_row(x=630, left=400, right=760, feet=602, facing="right", action="wait", reason="empty")
        assert not _step_search_and_ledge(pipe, mover, r_after, img, stall_t + dt, (), None)
    assert pipe.search.direction == "left" and "right" in pipe.search.visited

    # Case 2: slow progress exceeding hop_timeout_sec still yields and backs off.
    pipe2 = _make_pipe()
    pipe2.search.direction = "right"
    mover2 = LedgeMover(cfg)
    # Build two votes at x=570 (dist=190).
    for t in (1.0, 1.05):
        r = _base_row(x=570, left=400, right=760, feet=602, facing="right")
        mover2.step_idle(pipe2, pipe2.route, r, img, t, (), None)
    assert r["reason"] == "ledge_approach"
    # Keep advancing by >= min_progress_px (12px) every 0.45s so stall_sec never trips, until hop_timeout_sec.
    for t, x in ((1.50, 584), (1.95, 598), (2.40, 612)):
        r = _base_row(x=x, left=400, right=760, feet=602, facing="right")
        assert mover2.step_idle(pipe2, pipe2.route, r, img, t, (), None)
        assert r["reason"] == "ledge_approach"
    r_cap = _base_row(x=626, left=400, right=760, feet=602, facing="right")
    assert not mover2.step_idle(pipe2, pipe2.route, r_cap, img, 1.05 + cfg["hop_timeout_sec"] + 0.02, (), None)
    assert mover2.pending is None and mover2.approach_sig is None


def test_candidate_change_clears_approach_and_does_not_lock():
    cfg = _load_assassin_cfg()
    img_r = _canvas()
    _draw_floor_block(img_r, 200, 760, 600)
    _draw_floor_block(img_r, 760, 1120, 540)
    img_l = _canvas()
    _draw_floor_block(img_l, 200, 440, 540)
    _draw_floor_block(img_l, 440, 1120, 600)

    pipe = _make_pipe()
    pipe.search.direction = "right"
    mover = LedgeMover(cfg)
    for t in (1.0, 1.05):
        r = _base_row(x=630, left=400, right=760, feet=602, facing="right")
        mover.step_idle(pipe, pipe.route, r, img_r, t, (), None)
    assert mover.approach_sig is not None and mover.pending[1] == "right"

    # Candidate switches to left ledge -> clears approach timer, drops to 1 vote, no lock.
    pipe.search.direction = "left"
    pipe.search.edge_frames = 2
    r_switch = _base_row(x=570, left=440, right=820, feet=602, facing="left", edge_reached="right")
    assert not mover.step_idle(pipe, pipe.route, r_switch, img_l, 1.10, (), None)
    assert mover.approach_sig is None and mover.pending_votes == 1 and mover.pending[1] == "left"
    assert pipe.search.direction == "left" and pipe.search.edge_frames == 2 and r_switch["edge_reached"] == "right"


@pytest.mark.parametrize("override", [
    dict(action="attack", reason="direct", eligible=True),
    dict(action="attack", reason="local_attack", eligible=True),
    dict(supply="potion_hp"),
    dict(hungry=True),
    dict(action="wait", reason="cooldown"),
    dict(action="pause", reason="late_scan"),
    dict(camera=dict(view="uncertain")),
])
def test_attack_supply_and_safety_immediately_yield_during_approach(override):
    cfg = _load_assassin_cfg()
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)

    pipe = _make_pipe()
    pipe.search.direction = "right"
    mover = LedgeMover(cfg)
    for t in (1.0, 1.05):
        r = _base_row(x=630, left=400, right=760, feet=602, facing="right")
        assert mover.step_idle(pipe, pipe.route, r, img, t, (), None) or t == 1.0
    assert mover.approach_sig is not None

    pipe.search.direction = "left"
    pipe.search.edge_frames = 2
    interrupt = _base_row(x=640, left=400, right=760, feet=602, facing="right", edge_reached="right", **override)
    assert not mover.step_idle(pipe, pipe.route, interrupt, img, 1.10, (), None)
    assert mover.pending is None and mover.approach_sig is None
    assert pipe.search.direction == "left" and pipe.search.edge_frames == 2
    assert interrupt["edge_reached"] == "right"
