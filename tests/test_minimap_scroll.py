"""Offline registration, bounds storage, safety arbitration and stationary home."""
from dataclasses import replace
import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision import patrol_bounds as pb
from src.decision.loadout import resolve
from src.decision.minimap_scroll import TerrainReference
from src.decision.stationary_anchor import StationaryAnchor
from src.decision.v09 import ROOT
from tests.test_bounded_patrol import _make_pipe, _row, _run_frame
from tools.patrol_setup import PatrolSetup, route_settings


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a")
    cfg = profile["vision"]["minimap"]["horizontal_scroll"]
    sig = np.zeros((34, 142), np.float32)
    sig[:, 30:50] = 100
    cfg["title_sha256"] = hashlib.sha256(sig.tobytes()).hexdigest()
    w, h = cfg["widget_size"]
    crop = np.random.default_rng(73).integers(0, 96, (h, w, 3), np.uint8)
    sample = pb.MiniSample(crop, (110.5, 135.5), sig)
    bounds = pb.Bounds(62, 130.5, 135.5, 2, 74.5, 118, 5)
    return profile, sample, bounds, route_settings(profile, "same")


def moved(sample, shift):
    return replace(sample, crop=np.roll(sample.crop, shift, axis=1))


def test_strategy_is_title_and_viewport_scoped(scene):
    profile, sample, _, opts = scene
    cfg = opts["horizontal_scroll"]
    assert TerrainReference.capture(sample, None) is None
    assert TerrainReference.capture(replace(sample, signature=sample.signature + 1), cfg) is None
    assert TerrainReference.capture(replace(sample, crop=sample.crop[:-1]), cfg) is None
    assert "horizontal_scroll" not in route_settings(profile, "paired")
    ref = TerrainReference.capture(sample, cfg)
    assert ref.align(moved(sample, -5))["corrected_x"] == 115.5
    assert ref.align(moved(sample, 3))["corrected_x"] == 107.5
    mixed = moved(sample, -5)
    mixed.crop[:, 110:] = moved(sample, 4).crop[:, 110:]
    assert ref.align(mixed)["reason"] == "terrain_disagreement"
    assert ref.align(replace(sample, crop=np.zeros_like(sample.crop)))["corrected_x"] is None


def test_native_title_variants_are_independent_and_keep_existing_annotations(scene):
    from src.core.minimap_reference import decode_reference, encode_reference

    _, sample, _, opts = scene
    cfg = opts["horizontal_scroll"]
    prior = {k: v for k, v in cfg.items() if k != "variants"}
    original = TerrainReference.capture(sample, cfg)
    old = encode_reference(prior, original.image.tobytes())
    assert original.pack(sample) == old
    other = replace(sample, signature=sample.signature + 1)
    variant = cfg["variants"][0]
    variant["title_sha256"] = hashlib.sha256(other.signature.tobytes()).hexdigest()
    ref = TerrainReference.capture(other, cfg)
    assert ref.cfg == variant and decode_reference(ref.cfg, old) is None
    for shift in (-72, 0, 72):
        assert ref.align(moved(other, shift))["corrected_x"] == other.xy[0] - shift
    # Even three matching sections cannot overrule a fourth conflicting one.
    mixed = moved(other, -5)
    mixed.crop[:, 140:] = moved(other, 4).crop[:, 140:]
    assert ref.align(mixed)["reason"] == "terrain_disagreement"
    # A single remaining strip cannot authorize a position.
    sparse = replace(other, crop=other.crop.copy())
    sparse.crop[:, 73:] = 0
    assert TerrainReference.capture(sparse, cfg).align(sparse)["corrected_x"] is None
    assert ref.align(sample)["reason"] == original.align(other)["reason"] == "terrain_title"
    assert TerrainReference.capture(sample, cfg).pack(sample) == old


def test_both_strips_ignore_occlusion_and_require_shared_terrain(scene):
    from src.decision.minimap_scroll import _planes, _strip_scores

    _, sample, _, opts = scene
    cfg = opts["horizontal_scroll"]
    ref = TerrainReference.capture(sample, cfg)
    # The player moved along the edge but the viewport stayed still.
    edge = replace(sample, xy=(76.5, 135.5), crop=sample.crop.copy())
    edge.crop[133:139, 74:80] = [0, 255, 255]
    trace = ref.align(edge)
    assert trace["corrected_x"] == 76.5 and trace["confidence"] > 0.999
    # Both markers can move independently while the camera pans.
    camera = moved(edge, -17)
    camera = replace(camera, xy=(edge.xy[0]-17, edge.xy[1]))
    assert ref.align(camera)["corrected_x"] == 76.5
    # Verify masked candidate scores against direct paired-pixel correlation.
    x = cfg["strip_x"][0]
    strip = ref.image[:, x:x+cfg["strip_width"]].copy()
    strip[18:26, 1:21] = 255
    current = np.roll(ref.image, 9, axis=1)
    current[30:40, x+12:x+28] = 255
    scores = _strip_scores(strip, _planes(current), cfg)
    for start in (x, x+9, x+15):
        patch = current[:, start:start+strip.shape[1]]
        keep = (strip != 255) & (patch != 255)
        expected = np.corrcoef(strip[keep], patch[keep])[0, 1]
        assert scores[start] == pytest.approx(expected, abs=1e-5)
    strip[:, :strip.shape[1]//2] = 255
    assert not np.isfinite(_strip_scores(strip, _planes(current), cfg)).any()


def test_reproject_editor_bounds_and_preserve_old_record(scene):
    profile, sample, bounds, opts = scene
    key = profile["profile_name"], "test"
    old = dict(opts)
    old.pop("horizontal_scroll")
    legacy = pb.save_bounds(*key, sample, bounds, old)
    assert pb.load_bounds(*key, sample, old) == bounds
    assert pb.load_bounds(*key, sample, opts) is None
    path = pb.save_bounds(*key, sample, bounds, opts, replace_current=True)
    assert path != legacy and legacy.exists()
    assert pb.load_bounds(*key, moved(sample, -5), opts) == pb.Bounds(57, 125.5, 135.5, 2, 69.5, 113, 5)
    setup = PatrolSetup(*key, opts)
    setup.reader = Mock(read=lambda frame: frame)
    metadata = setup.select(moved(sample, -5), check_only=True)
    assert metadata["bounds"]["left"] == 57
    assert metadata["terrain"]["features"]
    assert not setup.allow_lease(moved(sample, -10), "right")
    with pytest.raises(ValueError, match="重新标注"):
        empty = PatrolSetup(profile["profile_name"], "new", opts)
        empty.reader = setup.reader
        empty.select(sample, check_only=True)
    data = json.loads(path.read_text(encoding="utf8"))
    data["terrain"]["sha256"] = ""
    path.write_text(json.dumps(data), encoding="utf8")
    assert pb.load_bounds(*key, sample, opts) is None


def test_bind_lease_and_arbitration_use_annotation_frame(scene):
    profile, sample, bounds, opts = scene
    setup = PatrolSetup(profile["profile_name"], "test", opts)
    setup.sample, setup.bounds = sample, bounds
    setup.reader = Mock(read=lambda frame: frame)
    setup.reader.same_map.return_value = True
    pipe = _make_pipe()
    pipe.floor_strategy = "same"
    setup.bind(pipe, moved(sample, -5))
    policy = pipe.patrol_bounds
    assert policy.assess_minimap(moved(sample, -5)).xy == (115.5, 135.5)
    assert not setup.allow_lease(moved(sample, -9), "right")
    assert setup.allow_lease(moved(sample, -9), "left")
    for reason in ("narrow_support", "edge_guard", "await_support"):
        row = _run_frame(policy, pipe, _row("pause", reason, left=None), moved(sample, 3), 1.0)
        assert row["minimap_terrain"]["shift_x"] == 3
        assert row["patrol_bounds"]["xy"] == [107.5, 135.5]
        assert row["action"] == "pause" and "marked_walk" not in row
        outside = _run_frame(policy, pipe, _row("pause", reason), moved(sample, -9), 1.1)
        assert outside["action"] == "pause" and "marked_walk" not in outside
    bad = replace(sample, crop=np.zeros_like(sample.crop))
    assert not setup.allow_lease(bad, "right") and not setup.allow_lease(bad, "left")
    row = _run_frame(policy, pipe, _row("right", "explore", "right"), bad, 1.2)
    assert row["minimap_terrain"]["corrected_x"] is None
    assert row["reason"] == "terrain_uncertain" and row["action"] == "pause"
    row = _run_frame(policy, pipe, _row("right", "explore", "right"), None, 1.3 + policy.lost_timeout)
    assert pipe.stop_reason == "patrol_bounds_lost"
    with pytest.raises(ValueError):
        setup.bind(pipe, bad)


def test_standing_return_still_needs_second_measurement_and_support(scene):
    profile, sample, _, _ = scene
    anchor = StationaryAnchor(profile)
    anchor.reader = Mock()
    frame = np.zeros((796, 1366, 3), np.uint8)
    anchor.reader.same_map.return_value = True
    anchor._rock = Mock(return_value=None)
    anchor.support.span = Mock(return_value=(600, 790))
    origin = (683, 584)
    pos = (711, 584)
    anchor.reader.read.return_value = sample
    anchor.lock(frame, origin)

    def check(s):
        anchor.reader.read.return_value = s
        return anchor.check(frame, pos, origin, "stable", (0, 0))

    assert check(sample)[0] == "anchor_mismatch"
    assert check(moved(sample, -2)) == ("ok", 28, (600, 790))
    assert anchor.terrain_trace["corrected_x"] == 112.5
    assert check(moved(sample, -5))[0] == "anchor_mismatch"
    assert check(replace(sample, crop=np.zeros_like(sample.crop)))[0] == "terrain_uncertain"
    anchor.support.span.return_value = None
    assert check(moved(sample, -2))[0] == "origin_disconnected"
