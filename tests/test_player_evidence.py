"""No-desktop tests for MSCW localization diagnostics and the pending-glyph veto."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision.player_evidence import PlateSample, PlayerEvidence


def _scene():
    return SimpleNamespace(plate=SimpleNamespace(observation=None))


def _tick(tracker, scene, at, sample=None, **fields):
    tracker.begin(scene, at)
    if sample:
        scene.plate.observation = sample
    row = dict(camera=dict(view="stable", at=at), platform=None)
    row.update(fields)
    original = dict(row)
    tracker.finish(scene, row, at)
    result = row.pop("player_evidence")
    assert row == original
    return result


@pytest.mark.parametrize("reason, y, count, expected", [
    ("await_support", 59.5, 0, "airborne"),
    ("await_support", 62.5, 1, "landing"),
    ("await_support", 62.5, 0, "platform_missing"),
    ("await_support", 65.5, 0, "unknown"),
    ("edge_guard", 62.5, 0, "edge_guard"),
    ("confirm_landing", 62.5, 0, "landing"),
])
def test_support_wait_is_diagnostic_only(reason, y, count, expected):
    from src.telemetry.schema import clean_row

    scene = _scene()
    scene.support = SimpleNamespace(bounds=[(5, 50)] * count, cfg=SimpleNamespace(settle_frames=2))
    fields = dict(action="pause", reason=reason, position=[12, 13],
                  patrol_bounds=dict(state="inside", xy=[11, y], y=62.5, tolerance=2))
    tracker = PlayerEvidence(1)
    result = _tick(tracker, scene, 1, **fields)
    assert result["support_wait"] == expected
    assert clean_row(dict(player_evidence=result))["player_evidence"]["support_wait"] == expected
    assert "support_wait" not in _tick(tracker, scene, 1.1, action="attack")
    fields.update(reason="await_support", localization=dict(measured_map=False))
    assert _tick(tracker, scene, 1.2, **fields)["support_wait"] == "unknown"


def test_observed_plate_direction_history_and_marker_are_independent():
    scene = _scene()
    tracker = PlayerEvidence(1)
    first = _tick(tracker, scene, 3, PlateSample("full", .92456), position=(11, 12),
                  platform={"feet": 13}, facing="left", patrol_bounds=dict(state="inside", xy=[1, 2]))
    assert first == dict(plate="full", plate_score=.925, head="unknown", platform="available",
                         facing="left", camera="stable", marker="direct", fresh_plate=True)
    missing = _tick(tracker, scene, 3.25, PlateSample("missing", head="hint"),
                    head_only=True, patrol_bounds=dict(state="occluded", xy=None))
    assert missing == dict(plate="missing", head="hint", platform="missing", facing="unknown",
                           camera="stable", marker="missing", prior_plate_ms=250., fresh_plate=False)
    second = _tick(tracker, scene, 3.5, PlateSample("partial", .8), position=(11, 13),
                   camera=dict(view="shift", at=3.5), facing="back")
    assert second["prior_plate_ms"] == 500 and second["fresh_plate"] and second["facing"] == "back"
    stale = _tick(tracker, scene, 3.75)
    assert stale["plate"] == "unknown" and not stale["fresh_plate"] and stale["prior_plate_ms"] == 250


@pytest.mark.parametrize("kind", ["full_pending", "partial_pending"])
def test_pending_means_a_new_detector_object_during_this_specific_call(kind):
    tracker, scene = PlayerEvidence(1), _scene()
    scene.plate.observation = PlateSample(kind, .91, 1)
    tracker.begin(scene, 1)
    assert not tracker.pending(scene, 1)
    scene.plate.observation = PlateSample(kind, .91, 1)
    assert tracker.pending(scene, 1)
    assert not tracker.pending(scene, 1.1) and not tracker.pending(_scene(), 1)
    row = dict(camera=dict(view="stable"), patrol_bounds=dict(
        state="inside", xy=(1, 2), minimap_recovery=dict(reason="plate_pending")))
    tracker.finish(scene, row, 1)
    assert not tracker.pending(scene, 1)
    evidence = row["player_evidence"]
    assert evidence["plate"] == kind and evidence["confirmations"] == 1
    assert evidence["recovery_blocked"] and not evidence["fresh_plate"]


@pytest.mark.parametrize("sample", [
    PlateSample("full"), PlateSample("partial"), PlateSample("ambiguous"),
    PlateSample("missing"), PlateSample("missing", head="hint"),
    PlateSample("missing", head="pending"), PlateSample("full_pending", .9, 0),
])
def test_neither_stale_nor_non_glyph_or_ambiguous_evidence_triggers_the_veto(sample):
    tracker, scene = PlayerEvidence(1), _scene()
    tracker.begin(scene, 1)
    scene.plate.observation = sample
    assert not tracker.pending(scene, 1)


def test_camera_registration_is_independent_of_a_current_screen_only_match():
    tracker, scene = PlayerEvidence(1), _scene()
    _tick(tracker, scene, 2, PlateSample("full", .93), position=(1, 2))
    lost = _tick(tracker, scene, 2.1, local_reacquired=True, camera=dict(view="uncertain", at=2.1),
                 patrol_bounds=dict(state="inside", xy=(2, 3)))
    assert lost["plate"] == "local_full" and not lost["fresh_plate"]
    assert lost["marker"] == "direct" and lost["platform"] == "unknown"
    assert "prior_plate_ms" not in lost
    waiting = _tick(tracker, scene, 2.2, PlateSample("full", .96), position=(2, 3),
                    camera=dict(view="stable", at=2.2, waiting=True))
    assert waiting["camera"] == "recovering" and waiting["fresh_plate"]
    stopped = _tick(tracker, scene, 2.3, reason="stale_capture", camera=dict(view="stable", at=2.2))
    assert stopped["camera"] == stopped["plate"] == "unknown"
    assert "prior_plate_ms" not in stopped


@pytest.mark.parametrize("state,marker", [
    ("map_mismatch", "conflict"), ("map_review", "review"), ("off_layer", "off_layer"),
    ("lost", "missing"), ("outside_left", "direct"), ("unprepared", "unknown"),
])
def test_marker_state_and_stale_history_barriers(state, marker):
    tracker, scene = PlayerEvidence(1), _scene()
    _tick(tracker, scene, 5, PlateSample("full", .9), position=(2, 3))
    result = _tick(tracker, scene, 5.125, patrol_bounds=dict(state=state, xy=(2, 3)))
    assert result["marker"] == marker
    if marker in ("conflict", "review"):
        assert "prior_plate_ms" not in result
    assert "prior_plate_ms" not in _tick(tracker, scene, 6)
    _tick(tracker, scene, 7, PlateSample("full"), position=(1, 2))
    assert "prior_plate_ms" not in _tick(tracker, scene, 6.9)
    _tick(tracker, scene, 8, PlateSample("full"), position=(1, 2))
    assert "prior_plate_ms" not in _tick(tracker, _scene(), 8.1)


def test_standing_seed_and_unknown_values_never_impersonate_a_measured_plate():
    tracker, scene = PlayerEvidence(1), _scene()
    seed = _tick(tracker, scene, 1, position=(3, 4), camera=dict(view="stationary"))
    assert seed["plate"] == "seed" and not seed["fresh_plate"] and seed["platform"] == "unknown"
    unknown = _tick(tracker, scene, 1.1, PlateSample("PRIVATE", float("nan"), head="PRIVATE"),
                    camera=dict(view="PRIVATE"), facing="PRIVATE", position=(3, 4))
    assert "PRIVATE" not in repr(unknown)
    assert "plate_score" not in unknown and not unknown["fresh_plate"] and "prior_plate_ms" not in unknown


@pytest.fixture(scope="module")
def pictures():
    """Use the profile's actual glyph, search geometry and confirmation rules."""
    from src.core.config import config
    from src.decision.loadout import resolve
    from src.decision.recovery_v132 import RecoveringPlate, recovery_settings
    from src.decision.v09 import ROOT, settings, template
    from src.scene.motion import MotionSettings, Nameplate

    base = config.profile_data("mscw_classic")
    path = ROOT / "config/profiles" / base["profile_name"] / "loadouts.yaml"
    defaults = yaml.safe_load(path.read_text(encoding="utf8"))
    job = defaults["desktop_job"]
    character = defaults["default_characters"][job]
    preset = resolve(base, job, character, execute=False)
    key = preset["loadout"]["character"]["keybindings"]["attack"]
    profile = resolve(base, job, character, attack_key="jump+" + key, execute=False)
    cfg = settings(profile)
    glyph = template(cfg, cfg["plate"])
    detection = profile["vision"]["detection"]
    motion = MotionSettings(**detection["motion"])
    recovery = recovery_settings(profile)
    width, height = detection["mob_appearance"]["frame_size"]
    cx, cy = width // 2, height // 2
    h, w = glyph.shape
    displacement = motion.search_px + h

    def sample(dy=0, clipped=False):
        gray = np.zeros((height, width), np.uint8)
        x, y = cx - w // 2, cy - h // 2 + dy
        rows = round(h * recovery.partial_top_ratio) if clipped else h
        gray[y:y+rows, x:x+w] = glyph[:rows]
        return gray

    def detector():
        threshold = profile["vision"]["player_tracker"]["glyph_min_gray"]
        plate = Nameplate(sample(), (cx, cy), motion, threshold)
        return RecoveringPlate(plate, recovery)

    return SimpleNamespace(profile=profile, center=(cx, cy), detector=detector, full=sample(displacement),
                           partial=sample(clipped=True), midpoint=sample(displacement // 2),
                           ambiguous=sample(displacement) | sample(-displacement),
                           blank=np.zeros((height, width), np.uint8))


@pytest.fixture
def patrol(pictures, monkeypatch):
    from src.decision.bounded_patrol import BoundedPatrol
    from src.decision.patrol_bounds import Bounds
    from src.decision.v09 import command
    from tools import patrol_setup, trial_v15

    planner, actor, _ = trial_v15.variant()
    profile = pictures.profile
    pipe = planner(profile, pictures.center, Mock(waiting=False), executing=False, floor_strategy="same")
    pipe.scene.plate = pictures.detector()
    pipe.route = SimpleNamespace(phase="combat", deadline=30.)
    opts = patrol_setup.settings(profile, "same")
    span = opts["min_width_px"]
    marker = SimpleNamespace(xy=(2 * span, 2 * span))
    reader = SimpleNamespace(read=Mock(return_value=marker), same_map=lambda a, b: True)
    bounds = Bounds(span, 3 * span, 2 * span, opts["default_tolerance_px"])
    pipe.patrol_bounds = BoundedPatrol(reader, marker, bounds, opts)

    def localization_step(self, frame, captured, clock):
        # Isolate the actual detector, two bounds passes and v15 evidence
        # envelope. Do not run a camera, game client or input worker.
        position = self.scene.plate.locate(frame, (0, 0))[0]
        if not position and self.lost_at is None:
            self.lost_at = captured
        row = dict(frame=reader.read.call_count + 1, time=captured, phase="combat",
                   position=position, facing=None, platform=None, camera=dict(view="stable", at=captured),
                   travel=False, supply=getattr(self, "test_supply", None),
                   **command("pause", "position_recovery" if not position else "await_support"))
        self.patrol_bounds.prepare(self, row, frame, captured)
        self.patrol_bounds.enforce(self, row, captured)
        return row

    monkeypatch.setattr(trial_v15.MemoryPlatform, "step", localization_step)
    return pipe, actor, reader


@pytest.mark.parametrize("kind", ["full", "partial"])
def test_new_glyph_candidate_vetoes_only_the_pulse_and_releases_previous_lease(patrol, pictures, kind):
    pipe, actor_factory, reader = patrol
    profile = pictures.profile
    first = pipe.step(getattr(pictures, kind), 1.)
    assert first["position"] is None and first["action"] == "pause"
    assert first["reason"] == "position_recovery" and not first["eligible"] and not first["travel"]
    assert first["player_evidence"]["plate"] == kind + "_pending"
    assert first["player_evidence"]["recovery_blocked"]
    assert first["patrol_bounds"]["minimap_recovery"]["pulse_count"] == 0
    assert pipe.scene.plate.center == pictures.center and reader.read.call_count == 1

    # Only an in-memory key recorder is installed. Publishing the pause must
    # immediately release an old movement lease, even before an apply cycle.
    keys = Mock()
    actor = actor_factory(keys, profile["keybindings"],
                          dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
                          pipe.policy.cfg, lambda: None, 30., pipe.supply_guard.hp_stop_pct,
                          clock=lambda: 1., cfg=pipe.cfg, supply_keys=pipe.v10_cfg["keybindings"],
                          supply_guard=Mock(), supply_pulse=.001)
    actor.held, actor.press_row = "left", {}
    actor.publish(first, Mock())
    assert actor.held is None
    keys.key_up.assert_called_once_with(profile["keybindings"]["left"])
    keys.key_down.assert_not_called()
    confirmed = pipe.step(getattr(pictures, kind), 1.1)
    assert confirmed["position"] and confirmed["player_evidence"]["fresh_plate"]
    assert confirmed["player_evidence"]["plate"] == kind
    assert "recovery_blocked" not in confirmed["player_evidence"] and reader.read.call_count == 2


def test_intermediate_capture_avoids_a_false_loss(patrol, pictures):
    pipe, _, _ = patrol
    for at, frame in ((1., pictures.midpoint), (1.1, pictures.full)):
        row = pipe.step(frame, at)
        assert row["player_evidence"]["plate"] == "full"
        assert row["player_evidence"]["fresh_plate"]
        assert "minimap_recovery" not in row["patrol_bounds"]


@pytest.mark.parametrize("frame_name,kind", [("blank", "missing"), ("ambiguous", "ambiguous")])
def test_unconfirmed_match_cannot_veto_a_different_frame(patrol, pictures, frame_name, kind):
    pipe, _, _ = patrol
    assert pipe.step(pictures.full, 1.)["player_evidence"]["recovery_blocked"]
    row = pipe.step(getattr(pictures, frame_name), 1.1)
    assert row["player_evidence"]["plate"] == kind and row["position"] is None
    assert row["reason"] == "minimap_recovery" and not row["eligible"]
    assert row["patrol_bounds"]["minimap_recovery"]["pulse_count"] == 1


def test_confirmation_preserves_supplies_and_cannot_extend_timeout(patrol, pictures):
    pipe, _, _ = patrol
    pipe.test_supply = "potion_hp"
    priority = pipe.step(pictures.full, 1.)
    assert priority["supply"] == "potion_hp" and priority["player_evidence"]["plate"] == "full_pending"
    assert "recovery_blocked" not in priority["player_evidence"]
    pipe.scene.plate = pictures.detector()
    pipe.test_supply = None
    row = pipe.step(pictures.full, pipe.lost_at + pipe.recovery.timeout_s)
    assert row["action"] == "pause" and row["reason"] == "minimap_recovery_stopped"
    assert row["patrol_bounds"]["minimap_recovery"]["reason"] == "recovery_timeout"
    assert "recovery_blocked" not in row["player_evidence"]
