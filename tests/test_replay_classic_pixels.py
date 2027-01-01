"""Replay only authorized CN journal JPEGs. No window, controller or live OCR."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import pytest

from src.core.config import config
from src.core.patrol_images import TailImages, encode_jpeg
from src.decision.classic_patrol import ClassicRoute
from src.replay.pixels import ReplayError, replay_pixels
from src.version import __version__
from tests.test_classic_session_v19 import _fixture


@pytest.fixture(scope="module")
def jpeg():
    make = _fixture(config.profile_data("classic_cn"))

    def encode(**kwargs):
        return cv2.imencode(".jpg", make(72, **kwargs))[1].tobytes()

    return dict(normal=encode(hp_ratio=.82), low=encode(hp_ratio=.08),
                mob=encode(mob=590, hp_ratio=.82), ambiguous=encode(second_marker_xy=(95, 60)))


def _write(folder, log, rows):
    (folder / "summary.json").write_text(json.dumps(log), encoding="utf8")
    (folder / "trial.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def _run(folder, data, *, mode="auto", full=False):
    log = dict(phase="SECRET", version=__version__, execute=True, route_mode=mode, job="thief",
               record_mode="full" if full else "final_tail", combat="target", range_px=200,
               bounds_source="surface", outer=[32, 120], left=46, right=102, anchor_y=60,
               height_tolerance=3, hp_stop_pct=10, hp_pct=50, mp_pct=0, stop="focus")
    if mode == "stationary":
        log.update(outer=None, left=None, right=None, height_tolerance=None, bounds_source="stationary")
    rows = []
    for index, jpeg in enumerate(data, 1):
        at = index / 10.
        row = dict(frame=index, frame_time=at, elapsed=round(at, 2), action="wait", reason="no_target",
                   sent="wait", player=[999, 555], target=dict(dx=567, dy=789), xy=[1, 1])
        rows.append(row)
        if jpeg:
            if full:
                filename = row["image"] = f"frame_{index:06d}.jpg"
            else:
                filename = f"tail_{index}.jpg"
                log.setdefault("tail", []).append(dict(frame=index, time=at, file=filename))
            (folder / filename).write_bytes(jpeg)
    _write(folder, log, rows)
    return log, rows


@pytest.mark.parametrize("mode", ["stationary", "auto", "same"])
@pytest.mark.parametrize("full", [True, False])
def test_native_decisions_and_compressed_marker_are_independent_of_history(tmp_path, jpeg, mode, full):
    _run(tmp_path, [None, jpeg["normal"], jpeg["normal"]], mode=mode, full=full)
    report = replay_pixels(tmp_path, samples_root=tmp_path, published_only=True)
    assert report["profile"] == "classic_cn" and report["mode"] == mode
    assert report["frames"] == report["comparison"]["comparable"] == 2
    assert not report["execute"] and report["historical_stop"] == "focus"
    assert report["source"] == ("full" if full else "tail")
    assert report["coverage"]["unsaved_decisions"] == 1
    assert report["coverage"]["first_frame"] == 2
    assert report["performance"]["decision_work_ms"]["n"] == 2
    assert report["coverage"]["jpeg_marker_recoveries"] == 2
    assert report["coverage"]["native_marker_reads"] == {"marker_missing": 2}
    assert all(r["jpeg_marker_used"] and r["native_marker"] == "marker_missing" for r in report["rows"])
    assert "offline_jpeg_marker_estimate" in report["limitations"]
    assert report["rows"][0]["action"] == ("wait" if mode == "stationary" else "right")
    assert report["rows"][0]["reason"] == "no_target"
    assert report["rows"][0]["historical"]["target_dx"] == 567
    assert "target_dx" not in report["rows"][0]
    assert "SECRET" not in json.dumps(report) and str(tmp_path) not in json.dumps(report)
    # Replay calibration must never modify the native detector.
    frame = cv2.imread(str(tmp_path / ("frame_000002.jpg" if full else "tail_2.jpg")))
    assert ClassicRoute(config.profile_data("classic_cn")).inspect(frame)[1] == "marker_missing"


def test_missing_and_ambiguous_dots_do_not_reuse_history(tmp_path, jpeg):
    _run(tmp_path, [jpeg["ambiguous"]], mode="same", full=True)
    report = replay_pixels(tmp_path)
    assert report["coverage"]["jpeg_marker_recoveries"] == 0
    assert report["rows"][0]["action"] == "wait"


@pytest.mark.skipif(not hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"), reason="OpenCV lacks 4:4:4")
def test_new_cn_recordings_keep_native_dot_and_jump_receipts(tmp_path):
    profile = config.profile_data("classic_cn")
    options = profile["classic_patrol"]
    image = _fixture(profile)(72, mob=590, hp_ratio=.82)
    blob = encode_jpeg(image, options["jpeg444_quality"])[1].tobytes()
    tail = TailImages(tmp_path, True, options)
    tail.capture(7, image, .7)
    tail.dump("health")
    assert (tmp_path / "tail_7.jpg").read_bytes() == blob
    assert encode_jpeg(image)[1].tobytes() == cv2.imencode(".jpg", image)[1].tobytes()
    log, rows = _run(tmp_path, [blob] * 4, full=True)
    log.update(jump_throw=True, skill_job="assassin")
    rows[0].update(sent="face_right", execute_done=.15)
    rows[1].update(sent="jump_low", press_time=.22, throw_owner="auto")
    rows[2].update(sent="attack", press_time=.33)
    _write(tmp_path, log, rows)
    report = replay_pixels(tmp_path)
    assert report["coverage"]["native_marker_reads"] == {"ok": 4}
    assert not report["coverage"]["jpeg_marker_recoveries"]
    assert [row["action"] for row in report["rows"]] == ["face_right", "jump_low", "attack", "wait"]
    rows[1]["throw_owner"] = "manual"
    _write(tmp_path, log, rows)
    assert replay_pixels(tmp_path)["rows"][2]["action"] != "attack"


@pytest.mark.parametrize("fault", ["none", "pending", "cooldown", "rejected", "different", "walk"])
def test_timed_only_uses_completed_prior_walk_and_previous_attack_clock(tmp_path, jpeg, fault):
    log, rows = _run(tmp_path, [None, None, jpeg["normal"]], full=True)
    log.update(combat="walk" if fault == "walk" else "timed", range_px=None)
    for index, row in enumerate(rows):
        row.update(frame_time=2. + index / 10., elapsed=2. + index / 10.)
    rows[1].update(sent="right", execute_done=2.15)
    if fault == "pending":
        rows[1]["execute_done"] = 2.25
    if fault == "cooldown":
        rows[0].update(sent="attack", press_time=2.05)
    if fault == "rejected":
        rows[1]["sent"] = "wait_ocr"
    if fault == "different":
        rows[1]["sent"] = "left"
    _write(tmp_path, log, rows)
    result = replay_pixels(tmp_path)["rows"][0]
    assert result["action"] == ("attack" if fault == "none" else "right")
    assert result["reason"] == ("timed_attack" if fault == "none" else "patrol_right")


def test_replay_settings_and_historical_cooldown_are_causal(tmp_path, jpeg):
    log, rows = _run(tmp_path, [jpeg["normal"], None, jpeg["normal"], jpeg["normal"]], full=True)
    rows[1].update(settings_applied=dict(hp_pct=90, mp_pct=0, one_shot=False, skip_aligned_turn=False),
                   action="potion_hp", sent="potion_hp", press_time=.35)
    _write(tmp_path, log, rows)
    report = replay_pixels(tmp_path)
    assert report["coverage"]["settings_applied"] == report["coverage"]["historical_cooldowns"] == 1
    assert [r["action"] for r in report["rows"]] == ["right", "potion_hp", "right"]
    limited = replay_pixels(tmp_path, limit=1)
    assert limited["frames"] == 1 and limited["coverage"]["limited"]
    assert not limited["coverage"]["settings_applied"]
    assert limited["recording_id"] != report["recording_id"]
    assert report["recording_id"] == replay_pixels(tmp_path)["recording_id"]


def test_low_hp_only_stops_no_exit_press(tmp_path, jpeg):
    log, rows = _run(tmp_path, [jpeg["low"], jpeg["normal"]])
    log.update(hp_stop_action="town")
    _write(tmp_path, log, rows)
    report = replay_pixels(tmp_path)
    assert report["frames"] == 1 and report["stop"] == "health"
    assert report["rows"][0]["action"] == "stop" and not report["rows"][0]["published"]
    assert not report["comparison"]["comparable"]


@pytest.mark.parametrize("fault", [
    "manual", "profile", "version", "bad_summary", "atlas", "paired", "paired_auto", "scroll", "traversal",
    "bad_frame", "backwards", "timestamp", "duplicate", "orphan", "missing", "invalid", "dimensions", "no_file",
])
def test_invalid_recordings_fail_closed(tmp_path, jpeg, fault):
    log, rows = _run(tmp_path, [jpeg["normal"], jpeg["normal"]])
    target = tmp_path / "tail_1.jpg"
    if fault == "manual":
        log["route_mode"] = "manual"
    elif fault == "profile":
        log["profile"] = "mscw_classic"
    elif fault == "version":
        log["version"] = "999.99.99"
    elif fault == "bad_summary":
        log["outer"] = [150, 1]
    elif fault == "atlas":
        log["bounds_source"] = "platform_atlas"
    elif fault == "paired":
        log["route_mode"] = "paired"
    elif fault == "paired_auto":
        log["bounds_source"] = "paired_library"
    elif fault == "scroll":
        rows[0]["minimap_terrain"] = {"offset": [1, 0]}
    elif fault == "traversal":
        log["tail"][0]["file"] = "../SECRET.jpg"
    elif fault == "bad_frame":
        rows[0]["frame"] = True
    elif fault == "backwards":
        rows[1]["frame_time"] = 0
    elif fault == "timestamp":
        rows[1]["frame_time"] += .001
    elif fault == "duplicate":
        log["tail"].append(log["tail"][0])
    elif fault == "orphan":
        rows.pop()
    elif fault == "missing":
        target.unlink()
    elif fault == "invalid":
        target.write_bytes(b"invalid")
    elif fault == "dimensions":
        target.write_bytes(cv2.imencode(".jpg", cv2.imread(str(target))[:100])[1].tobytes())
    elif fault == "no_file":
        log["tail"] = []
    _write(tmp_path, log, rows)
    with pytest.raises(ReplayError) as exc:
        replay_pixels(tmp_path)
    assert "SECRET" not in str(exc.value) and str(tmp_path) not in str(exc.value)


def test_full_rejects_untrusted_names_even_past_limit(tmp_path, jpeg):
    log, rows = _run(tmp_path, [jpeg["normal"], jpeg["normal"]], full=True)
    rows[-1]["image"] = "../another.jpg"
    _write(tmp_path, log, rows)
    with pytest.raises(ReplayError, match="filename"):
        replay_pixels(tmp_path, limit=1)


def test_strike_samples_merge_by_frame_and_reject_wrong_suffix(tmp_path, jpeg):
    log, rows = _run(tmp_path, [None, jpeg["normal"], None, jpeg["normal"]])
    log["record_mode"] = "strikes"
    (tmp_path / "strike_1_1.jpg").write_bytes(jpeg["normal"])
    log["samples"] = [dict(frame=1, time=.1, file="strike_1_1.jpg")]
    _write(tmp_path, log, rows)
    report = replay_pixels(tmp_path)
    assert [row["frame"] for row in report["rows"]] == [1, 2, 4]
    assert "sparse_strike_samples" in report["limitations"]
    log["samples"][0]["file"] = "strike_1_3.jpg"
    _write(tmp_path, log, rows)
    with pytest.raises(ReplayError):
        replay_pixels(tmp_path)


def test_fresh_process_no_desktop_or_actuator(tmp_path, jpeg):
    _run(tmp_path, [jpeg["mob"]], mode="stationary")
    script = """
import sys
from pathlib import Path
class Offline:
    def find_spec(self, name, path, target=None):
        if name.startswith(("tools.patrol_platform", "src.capture.macos", "src.capture.windows",
                            "src.capture.win32", "src.input.windows", "src.input.macos", "mss", "pynput",
                            "PyQt", "PySide", "win32gui", "win32api", "keyboard", "Quartz")):
            raise AssertionError(name)
sys.meta_path.insert(0, Offline())
from src.replay.pixels import replay_pixels
from tools import classic_session
def deny(*a, **kw):
    raise AssertionError("No game session is allowed")
classic_session.ClassicActuator = classic_session.run_classic = classic_session._open_source = deny
report = replay_pixels(Path(sys.argv[1]), samples_root=Path(sys.argv[1]))
assert report["frames"] == 1 and not report["execute"]
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60,
                   cwd=Path(__file__).resolve().parents[1])
