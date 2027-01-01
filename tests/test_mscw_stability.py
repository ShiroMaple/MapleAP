"""Offline checks for short MSCW interruptions, without player or map assets."""
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.minimap_reference import decode_reference, encode_reference
from src.decision.bounded_patrol import BoundedPatrol
from src.decision.minimap_scroll import TerrainReference
from src.decision.patrol_bounds import MiniSample
from src.vision.map_observation import MapObserver, marker_mask
from tests.test_bounded_patrol import SETTINGS, _bounds, _make_pipe, _row, _run_frame, _sample


@pytest.fixture
def minimap():
    return config.profile_data("mscw_classic")["vision"]["minimap"]


def test_mask_full_and_clipped_glove_but_keep_specks_and_blocks(minimap):
    cfg = minimap["atlas"]
    for y in (15, 70):
        img = np.zeros((79, 208, 3), np.uint8)
        cv2.line(img, (8, y+1), (22, y+18), (255, 255, 255), 5)
        img[25:43, 48:63] = 255
        img[4:6, 74:76] = 255
        masked = marker_mask(img, (100, 50), cfg)
        assert masked[y+4, 10] and masked[y+5, 19]
        assert not masked[:, 45:80].any()
        assert not marker_mask(img, (100, 50), dict(cfg, cursor=None))[y+4, 10]


def test_blended_terrain_needs_consistent_strip_votes_and_verified_record(minimap):
    cfg = dict(minimap["horizontal_scroll"]["variants"][0])
    sig = np.zeros((34, 142), dtype=np.float32)
    cfg["title_sha256"] = MapObserver.map_id(sig)
    w, h = cfg["widget_size"]
    rng = np.random.default_rng(18)
    pixels = rng.integers(0, 41, (h, w, 1), dtype=np.uint8).repeat(3, axis=2)
    sample = MiniSample(pixels, (110.5, 135.5), sig)
    ref = TerrainReference.capture(sample, cfg)
    old = {k: v for k, v in cfg.items() if k != "strip_detail"}
    old["marker_mask"] = {k: v for k, v in cfg["marker_mask"].items() if k != "cursor"}
    record = encode_reference(old, ref.image.tobytes())
    assert decode_reference(cfg, record) == ref.image.tobytes()
    assert decode_reference(dict(cfg, min_texture=9), record) is None
    assert decode_reference(cfg, dict(record, sha256="")) is None
    light = np.linspace(0, 80, h).astype(np.uint8)[:, None, None]
    shifted = replace(sample, crop=np.roll(pixels, 9, axis=1) + light)
    assert TerrainReference.capture(sample, old).align(shifted)["shift_x"] is None
    match = ref.align(shifted)
    assert match["shift_x"] == 9 and match["detail_strips"] >= 2
    shifted.crop[:, 112:] = (np.roll(pixels, -6, axis=1) + light)[:, 112:]
    assert ref.align(shifted)["reason"] == "terrain_disagreement"
    assert ref.align(replace(sample, signature=sig+1))["shift_x"] is None


def _registered(minimap, initial):
    reader = Mock(is_route_map=True)
    reader.read.return_value = initial
    reader.same_map.return_value = True
    reader.trace = dict(reason="ok", raw_xy=list(initial.xy))
    opts = dict(SETTINGS, lost_timeout_sec=3, terrain_retry_sec=minimap["terrain_retry_sec"])
    policy = BoundedPatrol(reader, _sample(), _bounds(), opts)
    pipe = _make_pipe()
    _run_frame(policy, pipe, _row(), None, 1.)
    reader.read.return_value = None
    reader.trace = dict(reason="low_confidence", raw_xy=list(initial.xy))
    return policy, pipe, reader


def test_weak_terrain_waits_without_input_then_recovers_or_times_out(minimap):
    for recover in (True, False):
        policy, pipe, reader = _registered(minimap, _sample())
        for t in (2., 5.1, 7.99):
            row = _run_frame(policy, pipe, _row("right", "explore", "right"), None, t)
            assert row["action"] == "pause" and row["patrol_bounds"]["xy"] is None
            assert pipe.stop_reason is None and not policy.assess_minimap(None).allows("right")
        if recover:
            reader.read.return_value = _sample()
            reader.trace = dict(reason="ok", raw_xy=list(_sample().xy))
        _run_frame(policy, pipe, _row(), None, 8.)
        assert pipe.stop_reason == (None if recover else "patrol_bounds_lost")
        if recover:
            assert policy.lost_since is None


def _integrated_terrain(minimap):
    """Exercise the final V0.15+ stop gate, which used to overrule the route at 3 s."""
    from src.decision.mscw_position import MscwPosition
    from tests.test_stationary import _profile
    from tools.trial_v15 import _RunOptions
    policy, fake, reader = _registered(minimap, _sample())

    class Steps:
        def step(self, frame, captured, clock):
            return _run_frame(policy, self, _row("right", "explore", "right", supply=self.pending),
                              frame, captured)

        def stop(self, reason):
            self.stop_reason = reason
            return dict(action="pause", reason=reason, eligible=False, side=None)

    class Integrated(_RunOptions, Steps):
        def __init__(self):
            self.__dict__.update(vars(fake))
            del self.stop
            self.pending = None
            self.position_fusion = MscwPosition(_profile(), False)
            self._player_evidence = Mock()
            self.floor_strategy = "same"
            self.combat_mode = "target"

    return Integrated(), reader


@pytest.mark.parametrize("end", ["confirmed", "timeout", "ambiguity", "missing_marker"])
def test_registered_terrain_deadline_governs_final_position_gate(minimap, end):
    pipe, reader = _integrated_terrain(minimap)
    image = np.zeros((40, 40, 3), np.uint8)
    # Last pre-recovery sample at 30038 in the Forbidden Entrance run.
    for dt in (0., 2.99973845796, 3., 3.08):
        pipe.pending = "potion_hp" if dt == 3.08 else None
        row = pipe.step(image, 2.+dt)
        assert not pipe.stop_reason and not pipe.position_fusion.fix.expired
        assert row["reason"] == "terrain_uncertain" and not row.get("side")
        assert row["action"] == "pause" and row["supply"] == pipe.pending
        assert row["minimap_terrain"]["deadline"] == 8.
        assert row["minimap_terrain"]["deadline_source"] == "patrol_bounds"
        assert row["minimap_terrain"]["retry_remaining_sec"] == pytest.approx(6.-dt)
    pipe.pending = None
    if end == "confirmed":
        reader.read.return_value = _sample()
        reader.trace = dict(reason="ok", raw_xy=list(_sample().xy))
        assert pipe.step(image, 7.99)["localization"]["state"] == "confirmed"
        assert not pipe.stop_reason
    else:
        if end == "ambiguity":
            reader.trace["reason"] = "terrain_ambiguous"
        elif end == "missing_marker":
            reader.trace["raw_xy"] = None
        else:
            pipe.step(image, 7.999)
            assert not pipe.stop_reason
        pipe.step(image, 8. if end == "timeout" else 5.1)
        assert pipe.stop_reason == "patrol_bounds_lost"


def test_terrain_retry_is_observable_without_exposing_native_samples():
    from src.telemetry.schema import clean_row
    safe = dict(reason="low_confidence", overlap=.97, detail_confidence=.89, detail_retry="pending",
                timeout_sec=6., retry_remaining_sec=2., deadline_source="patrol_bounds")
    raw = dict(safe, raw_xy=[5, 6], candidate_offset=[2, 3], title="private", deadline=14.)
    row = clean_row(dict(reason="terrain_uncertain", minimap_terrain=raw))
    assert row["reason"] == "terrain_uncertain"
    assert clean_row(row)["minimap_terrain"] == safe


@pytest.mark.parametrize("reason,xy", [
    ("minimap_lost", None), ("low_confidence", None), ("terrain_disagreement", [50., 86.5]),
])
def test_no_extra_time_for_missing_dot_or_disagreement(minimap, reason, xy):
    policy, pipe, reader = _registered(minimap, _sample())
    reader.trace = dict(reason=reason, raw_xy=xy)
    for t in (2., 5.):
        _run_frame(policy, pipe, _row(), None, t)
    assert pipe.stop_reason == "patrol_bounds_lost"


@pytest.mark.parametrize("initial,stop", [
    (_sample(y=97), "patrol_bounds_off_layer"), (_sample(x=22), "patrol_bounds_timeout"),
])
def test_weak_terrain_cannot_extend_fall_or_escape_deadline(minimap, initial, stop):
    policy, pipe, reader = _registered(minimap, initial)
    for t in (3., 5.):
        _run_frame(policy, pipe, _row(), None, t)
    assert pipe.stop_reason == stop
