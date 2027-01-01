"""Read-only evidence is bounded both before serialization and after disk reads."""
import json
from time import time

from src.telemetry import storage
from src.telemetry.model import RunModel
from src.telemetry.reader import Monitor
from src.telemetry.schema import clean_row


def test_plate_pending_distinguishes_screen_coordinates_from_marker(tmp_path):
    model = RunModel(run_id="a"*32, console_id="b"*32, segment_id=1, started=0.,
                     profile="mscw_classic", mode="patrol", execute=True)
    model.accept("running", .01)
    model.accept("decision", .1, dict(frame=1, time=.05, position=[42, 25], hp=80))
    model.accept("decision", .3, dict(
        frame=3, time=.25, position=None, action="pause", reason="position_recovery",
        patrol_bounds=dict(xy=[12.5, 18.5], user_note="private-text"), hp=80,
        player_evidence=dict(plate="full_pending", marker="direct", head="unknown", facing="unknown",
                             camera="shift", prior_plate_ms=200., plate_score=1., confirmations=1,
                             recovery_blocked=True, fresh_plate=False, label="private-text"),
        timing=dict(load_level=1, supply_check_age_ms=14.2, title="private-text")))
    snapshot = model.snapshot(.31, time())
    assert "private-text" not in json.dumps(snapshot)
    storage.write(tmp_path, snapshot)
    reader = Monitor(tmp_path)
    status = reader.get_status()
    row = status["decision"]
    assert "position" not in row and row["has_position"] is False
    assert row["minimap"] == [12.5, 18.5]
    assert row["player_evidence"]["marker"] == "direct"
    assert row["player_evidence"]["plate"] == "full_pending"
    assert not row["player_evidence"]["fresh_plate"] and row["player_evidence"]["recovery_blocked"]
    detail = reader.explain_event(status["run_id"], status["seq"])
    assert detail["event"]["kind"] == "position_lost"
    assert detail["event"]["player_evidence"] == row["player_evidence"]
    assert detail["event"]["timing"] == {"load_level": 1, "supply_check_age_ms": 14.2}
    # A malformed snapshot cannot turn a free-form string into an instruction.
    snapshot["last"]["decision"]["player_evidence"].update(
        plate="private-text", template="private-text", marker=["private-text"], confirmations=True,
        prior_plate_ms=-1, plate_score=2, recovery_blocked=1)
    snapshot["written_at"] = time() + .001
    storage.write(tmp_path, snapshot)
    sanitized = reader.get_status()["decision"]["player_evidence"]
    assert "private-text" not in json.dumps(sanitized)
    assert sanitized["plate"] == sanitized["marker"] == "unknown"
    assert not set(sanitized) & {"prior_plate_ms", "plate_score", "recovery_blocked", "confirmations"}


def test_stationary_return_and_terrain_survive_live_projection_without_raw_inputs(tmp_path):
    model = RunModel(run_id="a"*32, console_id="b"*32, segment_id=1, started=0.,
                     profile="mscw_classic", mode="stationary", execute=False)
    model.accept("running", .01)
    model.accept("decision", .2, dict(frame=3, time=.16, reason="stationary_return",
                 return_status="returning", return_dx=-81, return_priority_px=64, return_attempts=1,
                 timing=dict(return_ms=2.1, return_ground_ms=1.2),
                 return_observation={"private": "private-text"},
                 minimap_terrain=dict(shift_x=5, confidence=.88, reason="ok", title="private-text")))
    snapshot = model.snapshot(.3, time())
    assert "private-text" not in json.dumps(snapshot)
    storage.write(tmp_path, snapshot)
    row = Monitor(tmp_path).get_status()["decision"]
    assert (row["return_status"], row["return_dx"], row["return_priority_px"], row["return_attempts"]) == (
        "returning", -81, 64, 1)
    assert row["minimap_terrain"] == dict(shift_x=5, confidence=.88, reason="ok")
    assert row["timing"] == dict(return_ms=2.1, return_ground_ms=1.2)
    wire = clean_row(dict(patrol_bounds=dict(state="outside_left", xy=[12, 20], title="private-text"),
                          return_dx=float("nan"), return_cause="private-text", return_priority_px=-5,
                          minimap_terrain=dict(confidence=2, shift_x=True, reason="private-text")))
    assert wire == dict(patrol_state="outside_left", minimap=[12, 20], return_cause="unknown",
                        minimap_terrain={"reason": "unknown"})
    assert clean_row(wire) == wire


def test_target_observations_are_stable_under_multiple_projections():
    source = dict(target_dx=-70., target_dy=16., target_species="private-text",
                  inference={"evidence": "direct", "file": "private-text"},
                  target_hp=.98, target_name="private-text")
    wire = clean_row(source, internal=True)
    assert wire == {"target_dx": -70., "target_dy": 16., "target_evidence": "direct", "has_target": True}
    assert clean_row(wire, detail=True) == wire
    assert clean_row({"target_dx": float("nan"), "target_dy": float("inf"),
                      "player_evidence": "private-text"}) == {}
