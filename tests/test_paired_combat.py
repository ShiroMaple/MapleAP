"""Paired attack and entry regressions. Never send actual input."""
from unittest.mock import Mock
import json
import cv2
import pytest
from tests.test_close_throw import _make_executor, _make_pipe, _row
from tests.test_paired_patrol import pipeline
from tools.paired_setup import parse_pair
from src.decision.paired_patrol import PairedPatrol
from src.decision.bounded_patrol import marked_low_throw
from src.decision.patrol_bounds import MinimapReader
from src.decision.v09 import ROOT


@pytest.mark.parametrize("evidence,clearance,mode", [
    ("bar", 120, "low"), ("bar", 20, "ground"),
    ("direct", 120, "low"), ("direct", 20, "ground"), ("predicted", 200, "low")])
def test_local_cast(evidence, clearance, mode):
    _, cls, profile = _make_pipe()
    pipe, _, _ = pipeline()
    ex, keys = _make_executor(cls, pipe, profile, clock=1.02)
    r = _row(1., action="attack", reason="local_attack", side="right", eligible=True,
             stationary=True, combat_lock=True, target_dx=38., target_dy=-11.,
             paired_floor="lower", marked_clearance_px=clearance, patrol_bounds={"state":"inside"},
             inference=dict(evidence=evidence, adopted=True, target_age_sec=.2, memory_sec=.95))
    if evidence == "bar":
        assert not marked_low_throw(r, ex.close_throw)
        r["inference"].update(target_hp_measured=True, target_hp=.37)
    r["platform"] = None
    ex.publish(r, Mock())
    assert ex.apply(r, 1., 90.) == "attack"
    assert r["cast_mode"] == mode
    assert (r.get("jump_press_time") is not None) == (mode == "low")
    if mode == "low":
        assert r["cast_reason"] == ("paired_close" if evidence != "predicted" else "marked_prediction")
        assert ex.move_lease.paired_jump[0] == "lower"


def test_recorded_jump_height_entry_and_close_cast():
    directory = ROOT / "tests/fixtures/recordings_assassin/record_20261224_233544"
    if not (directory / "trial.json").exists():
        pytest.skip("Optional local recording")
    data = json.loads((directory / "trial.json").read_text())
    def frame(r):
        path = directory / f"{r['frame']}.jpg"
        if not path.exists():
            pytest.skip("Recording thinned")
        return cv2.imread(str(path))
    reader = MinimapReader(data["profile"])
    sample = reader.read(frame(data["rows"][0]))
    meta = data["patrol_bounds"]
    floors = parse_pair(meta["pair"], sample, meta["options"])
    pipe, _, _ = pipeline(tuple(data["plate"]))
    pair = pipe.paired = PairedPatrol(reader, sample, floors, meta["pair"]["rope_x"], meta["options"])
    pair.bind(pipe, "lower", sample)
    jumps = falls = entries = low = predicted = 0
    for r in data["rows"]:
        t = r["time"] - data["start"]
        if r["reason"] in ("switch_landed", "rebase_landing"):
            pair.bind(pipe, r["paired_floor"], reader.read(frame(r)))
            if pair.name == "upper":
                pair._start_entry(pipe.route, t, r["paired_xy"][0])
            continue
        if r.get("jump_press_time"):
            start = r["jump_press_time"] - data["start"]
            pipe.move_lease.paired_jump = pair.name, start, start + pipe.cfg["knockback"]["lookahead_sec"]
        if r["reason"] == "bounds_off_layer":
            image = frame(r)
            bp = pipe.patrol_bounds
            state = bp._classify(pipe, r, image, t)
            if t < 6:
                assert state.off_layer
                falls += 1
            else:
                assert r["paired_airborne"] and not state.off_layer
                assert not bp.verify_lease(pipe, image, "right", t).off_layer
                jumps += 1
        if pair.entry or (r.get("stationary") and r.get("sent") == "attack"):
            view = dict(r)
            pipe.patrol_bounds.mark_cast_space(view)
            pair.after_combat(pipe, view, t)
            if view["reason"] == "paired_inward":
                assert view["action"] == "right" and view["entry_target"] > 64
                entries += 1
                pair.entry = None
            if marked_low_throw(view, pipe.cfg["close_throw"]):
                if view["inference"]["evidence"] == "predicted":
                    predicted += 1
                    continue
                assert view["inference"]["evidence"] == "direct"
                low += 1
    assert predicted > 0
    assert (jumps, falls, entries, low) == (8, 13, 4, 1)


def test_jump_expires_and_entry_yields_to_safety():
    pipe, pair, reader = pipeline()
    bp = pipe.patrol_bounds
    pipe.move_lease.paired_jump = ("upper", 1., 1.7)
    assert bp.in_attack_jump(pipe, 1.4, 142.5)
    assert not bp.in_attack_jump(pipe, 1.8, 142.5)
    assert not bp.in_attack_jump(pipe, 1.4, 166.5)
    pair._start_entry(pipe.route, 1., 58.5)
    r = dict(position=(500, 500), facing="left", phase="combat", action="pause",
             reason="unconfirmed", supply="potion_hp",
             patrol_bounds=dict(xy=(58.5,147.5), allowed=["right"]))
    pair.after_combat(pipe, r, 1.05)
    assert r["action"] == "pause"
    r.pop("supply")
    pair.after_combat(pipe, r, 1.1)
    assert r["action"] == "right" and r["marked_walk"] == "right"
    r.update(action="pause", reason="late_scan")
    pair.after_combat(pipe, r, 1.15)
    assert r["action"] == "pause" and not pair.entry


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"inference": {"target_age_sec": 0.96}}, id="stale_prediction"),
        pytest.param({"inference": {"adopted": False}}, id="unadopted_prediction"),
        pytest.param({"marked_clearance_px": None}, id="missing_clearance"),
        pytest.param({"facing": "left"}, id="mismatched_facing"),
        pytest.param({"throw_mode": "high"}, id="high_mode"),
        pytest.param({"phase": "travel"}, id="travel"),
        pytest.param({"head_only": True}, id="head_only"),
        pytest.param({"knockback_inward": "right"}, id="knockback_inward"),
        pytest.param({"patrol_bounds": {"state": "outside_right"}}, id="outside_right"),
        pytest.param({"target_dy": 23, "inference": {"target_dy": 23}}, id="vertical_target"),
    ],
)
def test_marked_low_throw_rejects_invalid_rows(override):
    row = {
        "phase": "combat",
        "action": "attack",
        "eligible": True,
        "side": "right",
        "facing": "right",
        "stationary": True,
        "position": (100, 200),
        "camera": {"view": "stable"},
        "patrol_bounds": {"state": "inside"},
        "marked_clearance_px": 200,
        "reason": "local_attack",
        "target_dx": 30,
        "target_dy": 1,
        "inference": {
            "evidence": "predicted",
            "adopted": True,
            "target_age_sec": 0.2,
            "memory_sec": 0.95,
            "target_dx": 30,
            "target_dy": 1,
        },
    }
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(row.get(key), dict):
            row[key] = {**row[key], **value}
        else:
            row[key] = value
    close = {"max_dx_px": 90, "floor_tolerance_px": 22, "min_edge_margin_px": 64}
    assert not marked_low_throw(row, close)


@pytest.mark.parametrize("y,expected", [(109.5, "low"), (99.5, "ground")])
def test_same_marked_slope_cast_without_visible_support(y, expected):
    from tests.test_bounded_patrol import _sample, _run_frame
    from tests.test_patrol_interval import interval
    from tests.test_close_throw import _load_profile
    from tools.trial_v14 import variant

    profile = _load_profile()
    platform, executor, _ = variant()
    pipe = platform(profile, (500, 373), Mock(waiting=False), executing=False, floor_strategy="same")
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0., 120.)
    pipe.route.phase = "combat"
    bp = pipe.patrol_bounds = interval()
    bp.settings["start_y_tolerance_px"] = 1.5
    bp.reader.set_next(_sample(34., y))
    ex, keys = _make_executor(executor, pipe, profile, clock=1.02)
    r = _row(1., action="attack", reason="local_attack", side="right", eligible=True,
             stationary=True, combat_lock=True, target_dx=25., target_dy=-8.,
             inference=dict(evidence="predicted", adopted=True, target_age_sec=.2, memory_sec=.95))
    r["platform"] = None
    _run_frame(bp, pipe, r, None, 1.)
    ex.publish(r, Mock())
    assert ex.apply(r, 1., 90.) == "attack"
    assert r["cast_mode"] == expected
    sequence = [ex.travel["jump"]] if expected == "low" else []
    assert [c.args[0] for c in keys.key_down.call_args_list] == sequence + [ex.bindings["attack"]]
