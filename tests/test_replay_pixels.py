"""Offline replay contracts, using tiny generated frames and a profile-driven smoke test."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import player_samples
from src.core.config import config
from src.replay import pixels
from src.replay.pixels import ReplayError, replay_pixels
from src.vision.map_species import MapSpeciesProbe


PRIVATE = "NEVER_PUBLISH"


def _record(*rows, tail=None):
    return dict(profile="mscw_classic", version="0.19.4", floor_strategy="same",
                character=PRIVATE, job="assassin", rows=list(rows), tail=tail,
                stats=dict(final_only=tail is not None, mode="execute", stop="stale_result"))


def _write(folder, log):
    (folder / "trial.json").write_text(json.dumps(log), encoding="utf8")


def _picture(folder, name, value=0):
    image = np.full((8, 12, 3), value, np.uint8)
    (folder / name).write_bytes(cv2.imencode(".jpg", image)[1].tobytes())


@pytest.fixture
def scene(tmp_path, monkeypatch):
    folder = tmp_path / "录像"
    folder.mkdir()
    observed = SimpleNamespace(ticks=[], receipts=[], hp=80, alert=False, scans=0)

    class Planner:
        stop_reason = None

        def __init__(self, log, profile, first):
            assert Path(player_samples.get_runtime_root()) == tmp_path
            self.warning = pixels._RecordedWarning()
            self.supply_guard = SimpleNamespace(
                hp_stop_pct=20, hp_heal_pct=50,
                mark_sent=lambda kind, stamp: observed.receipts.append((kind, stamp)))
            self.discovery = SimpleNamespace(begin_frame=lambda image, at: None, scan_one=self.scan, scans=0)

        def scan(self):
            observed.scans += 1
            self.discovery.scans += 1
            return 0.5

        def read_vitals(self, image):
            return observed.hp, None

        def stop(self, reason):
            self.stop_reason = reason
            return dict(action="pause", reason=reason)

        def step(self, image, at, clock):
            from src.core.frame_work import note
            note("input_age_ms", 0)
            note("warning_ms", 0)
            note("unauthorized_ms", 0)
            note("pose_match_ms", 1)
            assert clock() == at
            observed.ticks.append((at, self.warning.waiting, self.supply_guard.hp_heal_pct,
                                   len(observed.receipts)))
            return dict(action="wait", reason="confirm_start", position=(1, 2),
                        side=PRIVATE, facing=PRIVATE, arbitrary=PRIVATE, sent="attack")

    def profile(_log):
        return {"vision": {"detection": {"mob_appearance": {"frame_size": [12, 8]}}}}

    def run(**options):
        original_config, original_root = config._config, player_samples.get_runtime_root
        try:
            return replay_pixels(folder, samples_root=tmp_path, **options)
        finally:
            assert original_config is config._config
            assert original_root is player_samples.get_runtime_root

    monkeypatch.setattr(pixels, "_profile", profile)
    monkeypatch.setattr(pixels, "_planner", Planner)
    monkeypatch.setattr(pixels, "AppearanceWatch",
                        lambda profile: SimpleNamespace(poll=lambda image, at: observed.alert))
    return folder, observed, run


def test_join_synthetic_frames_and_replay_recorded_clock(scene):
    folder, observed, run = scene
    log = _record(dict(frame=3, time=8.0, action="wait", reason="confirm_start", sent=PRIVATE),
                  dict(frame=7, time=8.125, action=PRIVATE, reason=PRIVATE),
                  dict(frame=8, time=8.75, reason="warning_startup", sent="potion_mp"))
    _write(folder, log)
    for item in log["rows"]:
        _picture(folder, f"{item['frame']}.jpg")
    first = run()
    assert observed.ticks == [(8, False, 50, 0), (8.125, False, 50, 0), (8.75, True, 50, 0)]
    assert observed.scans == 2
    assert first["source"] == "full" and first["frames"] == 3 and not first["execute"]
    assert first["historical_stop"] == "stale_result" and first["stop"] is None
    assert first["coverage"]["recording_sec"] == .75
    assert first["performance"]["decision_work_ms"]["n"] == 3
    assert first["performance"]["species_scan_ms"]["n"] == 2
    stages = first["performance"]["stages"]
    assert stages["pose_match_ms"]["p95"] == 1 and stages["health_ms"]["n"] == 3
    assert not {"warning_ms", "input_age_ms", "unauthorized_ms"}.intersection(stages)
    assert first["comparison"]["comparable"] == 3
    assert first["comparison"]["action_compared"] == first["comparison"]["action_matches"] == 1
    assert first["comparison"]["reason_compared"] == 2
    assert first["rows"][0]["historical"]["sent"] == "unknown"
    assert all("sent" not in r and "mp" not in r for r in first["rows"])
    assert PRIVATE not in json.dumps(first, allow_nan=False)
    second = run()
    first.pop("performance")
    second.pop("performance")
    assert first == second
    subset = run(limit=2)
    assert subset["coverage"]["limited"] and subset["coverage"]["available_frames"] == 3
    assert subset["frames"] == 2 and subset["coverage"]["last_frame"] == 7
    assert subset["recording_id"] != first["recording_id"]
    _picture(folder, "8.jpg", value=40)
    assert run(limit=2)["recording_id"] == subset["recording_id"]
    assert run()["recording_id"] != first["recording_id"]
    log["version"] = "0.19.3"
    _write(folder, log)
    assert run(limit=2)["recording_id"] != subset["recording_id"]


def test_tail_cold_start_shards_sparse_rows_and_prior_feedback(scene):
    folder, observed, run = scene
    entries = [dict(frame=i, time=i * .5, file=f"tail_{i}.jpg") for i in (3, 4, 5)]
    for entry in entries:
        _picture(folder, entry["file"])
    log = _record(tail=entries)
    log.update(row_shards=[dict(file="data.jsonl", count=3)], row_count=3, incident=dict(frame=4))
    _write(folder, log)
    settings = dict(hp_pct=60, mp_pct=55, one_shot=False, skip_aligned_turn=True)
    rows = [dict(frame=1, time=.5, settings_applied=settings, sent="potion_hp", press_time=.7),
            dict(frame=3, time=1.5, sent="potion_mp", press_time=2.2),
            dict(frame=5, time=2.5, sent="supply_discarded", press_time=2.5)]
    shard = folder / "data.jsonl"
    shard.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    report = run()
    assert observed.ticks == [(1.5, False, 60, 1), (2, False, 60, 1), (2.5, False, 60, 2)]
    assert observed.receipts == [("potion_hp", .7), ("potion_mp", 2.2)]
    assert report["historical_incident_frame"] == 4 and report["coverage"]["frames_after_incident"] == 1
    assert report["coverage"]["frames_without_history"] == 1
    assert report["comparison"]["comparable"] == 2
    assert report["comparison"]["action_compared"] == 0
    assert report["source"] == "tail" and "tail_cold_start" in report["limitations"]
    assert report["rows"][1]["historical"] is None
    assert report["coverage"]["settings_applied"] == 1
    assert report["coverage"]["historical_cooldowns"] == 2
    rows[0]["press_time"] = .6
    shard.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    assert run()["recording_id"] != report["recording_id"]
    log["stats"]["mode"] = "read_only"
    _write(folder, log)
    assert run()["coverage"]["historical_cooldowns"] == 0


@pytest.mark.parametrize("hp,alert,stop", [(None, False, "health"), (20, False, "health"),
                                          (21, True, "appearance_alert")])
def test_stop_before_planning_is_never_a_published_decision(scene, hp, alert, stop):
    folder, observed, run = scene
    observed.hp, observed.alert = hp, alert
    _write(folder, _record(dict(frame=1, time=1), dict(frame=2, time=2)))
    _picture(folder, "1.jpg")
    report = run()
    assert report["frames"] == 1 and report["stop"] == stop
    assert not report["rows"][0]["published"] and report["comparison"]["comparable"] == 0
    assert not observed.ticks and not observed.scans


@pytest.mark.parametrize("changes", [
    dict(profile="classic_cn"), dict(version="99.0.0"), dict(version="not_a_version"),
    dict(floor_strategy="paired"), dict(atlas_sha256=PRIVATE), dict(character=""),
    dict(rows=[]), dict(rows=[dict(frame=1, time=float("nan"))]),
    dict(rows=[dict(frame=1, time=1), dict(frame=2, time=1)]),
    dict(rows=[dict(frame=1, time=1), dict(frame=1, time=2)]),
    dict(row_shards=[dict(file="../outside.jsonl")]),
    dict(stats=dict(mode="execute", final_only=True), tail=[]),
    dict(stats=dict(mode="execute", final_only=True), tail=[dict(frame=1, time=1, file="../1.jpg")]),
    dict(stats=dict(mode="execute", final_only=True), tail=[dict(frame=1, time=2, file="tail_1.jpg")]),
])
def test_reject_invalid_recordings_before_decoding(scene, changes):
    folder, observed, run = scene
    log = _record(dict(frame=1, time=1))
    log.update(changes)
    _write(folder, log)
    _picture(folder, "1.jpg")
    _picture(folder, "tail_1.jpg")
    with pytest.raises(ReplayError) as exc:
        run()
    assert PRIVATE not in str(exc.value) and not observed.ticks


def test_missing_or_damaged_pixels_and_bad_limits(scene):
    folder, observed, run = scene
    _write(folder, _record(dict(frame=1, time=1)))
    with pytest.raises(ReplayError, match="Missing"):
        run()
    for payload in (b"", b"bad jpeg", cv2.imencode(".jpg", np.zeros((6, 6), np.uint8))[1].tobytes()):
        (folder / "1.jpg").write_bytes(payload)
        with pytest.raises(ReplayError, match="Invalid"):
            run()
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ReplayError, match="positive"):
            run(limit=invalid)
    assert not observed.ticks


def test_missing_local_character_fails_without_exposing_identity_or_leaking_config(tmp_path):
    log = _record(dict(frame=1, time=1))
    log["character"] = "local_" + "a" * 32
    _write(tmp_path, log)
    original, root = config._config, player_samples.get_runtime_root
    with pytest.raises(ReplayError, match="calibration") as exc:
        replay_pixels(tmp_path, samples_root=tmp_path)
    assert log["character"] not in str(exc.value) and str(tmp_path) not in str(exc.value)
    assert config._config is original and player_samples.get_runtime_root is root


def test_discovery_once_latest_capture_and_no_future_roster():
    calls = []

    def match(frame, poses, threshold):
        calls.append((frame, poses))
        return [dict(species=p[0]) for p in poses], []

    poses = [("a",), ("b",), ("c",)]
    probe = SimpleNamespace(poses=poses, candidates=poses[1:], candidate_species={"b", "c"},
                            settings=dict(candidate_batch=1, min_fraction=.5), identity=None,
                            iou=.5, match_poses=match)
    discovery = MapSpeciesProbe(probe, dict(discovery_interval_sec=.5, verified_interval_sec=2,
                                            roster_ttl_sec=5))
    assert discovery.scan_one() is None
    discovery.begin_frame("skipped", 1)
    discovery.begin_frame("latest", 1.1)
    assert discovery.scan_one() == .5 and not discovery.active_poses
    discovery.begin_frame("second", 1.6)
    assert discovery.active_poses == (poses[0],) and discovery.scan_one() == .5
    discovery.begin_frame("third", 2.1)
    assert discovery.active_poses == tuple(poses[:2])
    stopped = Event()
    stopped.set()
    assert discovery.scan_one(stopped) is None
    assert calls == [("latest", [poses[0]]), ("second", [poses[1]])]


def test_real_stationary_factory_no_desktop_or_input(tmp_path):
    """A real plate against blank pixels must stop at unreadable HP in a fresh process."""
    from src.decision.loadout import resolve
    from src.decision.v09 import settings, template

    profile = "mscw_classic"
    base = config.profile_data(profile)
    job, character = "assassin", "assassin_main"
    preset = resolve(base, job, character, execute=False)
    key = preset["loadout"]["character"]["keybindings"]["attack"]
    current = resolve(base, job, character, execute=False, attack_key="jump+" + key)
    loadout = current["loadout"]
    log = _record(dict(frame=1, time=1))
    log["stats"]["mode"] = "read_only"
    log.update(profile=profile, character=character, job=job, attack_mode=loadout["attack_mode"],
               skill=loadout["job"]["skill"], attack_strategy=loadout["job"]["attack_strategy"],
               attack_reach_px=current["combat"]["attack_reach_x"], floor_strategy="stationary",
               one_shot=False, predict_attacks=False, disabled_buffs=[], no_pet_food=False,
               stationary_return=False, stationary_loot=False, seconds=15,
               include_candidates=False, hp_pct=50, mp_pct=50)
    _write(tmp_path, log)
    width, height = current["vision"]["detection"]["mob_appearance"]["frame_size"]
    image = np.zeros((height, width, 3), np.uint8)
    cfg = settings(current)
    plate = template(cfg, cfg["plate"])
    h, w = plate.shape
    image[height//2:height//2+h, width//2:width//2+w] = plate[:, :, None]
    (tmp_path / "1.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
    script = """
import sys
from pathlib import Path
class NoDesktop:
    def find_spec(self, name, path, target=None):
        if name in ("tools.patrol_platform", "src.capture.macos_window", "src.capture.windows",
                    "src.capture.win32_window", "src.input.windows", "src.input.macos",
                    "src.capture.macos", "pynput", "mss", "pyautogui", "win32api", "win32gui",
                    "PyQt6", "PySide6"):
            raise AssertionError(name)
sys.meta_path.insert(0, NoDesktop())
from src.replay.pixels import replay_pixels
from src.safety import focus_guard
def fail(*args, **kwargs):
    raise AssertionError("Desktop call attempted")
focus_guard.FocusGuard = focus_guard.focus_target_window = focus_guard.is_window_focused = fail
from tools import trial_v15
trial_v15.main = trial_v15.runner.main = fail
directory = Path(sys.argv[1])
report = replay_pixels(directory, samples_root=directory)
assert report["stop"] == "health" and report["frames"] == 1 and not report["execute"]
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60,
                   cwd=Path(__file__).resolve().parents[1])
