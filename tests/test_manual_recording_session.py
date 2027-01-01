"""Exercise the real manual loop with synthetic frames, no game or OS input."""
import json
from threading import Thread

import cv2
import numpy as np
import pytest

from src.replay.records import summarize
from src.replay.review_source import ReviewSource
from tests.test_patrol_assist import _FakeClock, _FakeHarness, _FakeObserver, _base_argv, _wait_until
from tools import manual_review, patrol_assist
from tools.patrol_journal import iter_trial_rows


RECORD_ID = "manual_20270101_031500_123456"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(manual_review, "get_runtime_root", lambda: str(tmp_path))
    return tmp_path / "build/v015/gui/assassin_main" / RECORD_ID


def _argv(mode="full", *extra, execute=False):
    return _base_argv("--record-mode", mode, "--record-id", RECORD_ID, *extra,
                      mode="--execute" if execute else "--read-only")


@pytest.mark.parametrize("flags", [
    ("--record-mode", "full"), ("--record-id", RECORD_ID),
    ("--record-mode", "full", "--record-id", "../" + RECORD_ID),
    ("--record-mode", "full", "--record-id", RECORD_ID.replace("0101", "1339")),
    ("--record-mode", "full", "--record-id", RECORD_ID, "--character", ".."),
    ("--record-mode", "final_only", "--record-id", RECORD_ID, "--incident-clips"),
    ("--record-mode", "strikes", "--record-id", RECORD_ID),
])
def test_worker_rejects_unpaired_paths_and_invalid_permissions(flags):
    with pytest.raises(SystemExit):
        patrol_assist._parse_args(_base_argv(*flags, mode="--read-only"))


def test_focus_race_and_resume_share_one_recording_without_extra_capture(folder, monkeypatch):
    harness = _FakeHarness(monkeypatch, forbid_input_import=True, post_ok=False, listen_ok=False)
    clock = _FakeClock()
    monkeypatch.setattr(patrol_assist, "monotonic", clock)

    class Observer(_FakeObserver):
        def bind_review(self, clips, show):
            self.clips = clips
            self.show_evidence = show

        def event(self, kind, **payload):
            super().event(kind, **payload)
            if kind == "manual" and not payload["focused"]:
                harness.focused = True

    obs = Observer()

    def grab(n):
        clock.advance(0.04)
        if n == 2:
            harness.focused = False
        if n == 4:
            assert obs.clips.mark()
        if n >= 7:
            obs.set_stop("paused")
        return np.full((96, 128, 3), 20*n, dtype=np.uint8)

    harness.grab_hook = grab
    patrol_assist.run_manual(_argv("full", "--incident-clips", "--show-evidence"), observer=obs)
    assert harness.input_init_count == harness.focus_window_calls == 0
    assert harness.grab_count == 7
    assert [e["focused"] for e in obs.of_kind("manual")] == [True, False, True]
    final, = obs.of_kind("final")
    rec = final["recording"]
    assert final["reason"] == "paused" and final["elapsed"] == 0
    assert rec["captured"] == rec["rows"] == rec["saved"] == 5 and not rec["failed"]
    assert 0 < len(obs.decisions) < rec["captured"]
    assert obs.decisions[0][0]["_review"]["size"] == [128, 96]
    assert obs.clips.stats()["clips"] >= 1
    assert summarize(folder)["mode"] == "manual"
    assert [int(cv2.imread(str(folder / f"{i}.jpg"))[0, 0, 0]) for i in range(1, 6)] == [
        20, 60, 80, 100, 120
    ]
    rows = list(iter_trial_rows(folder / "trial.json"))
    assert all(r["action"] == "manual" and r["hp"] == 85 and r["mp"] == 70 for r in rows)
    assert not any(r.get("actions") for r in rows)


def test_output_collision_reports_once_and_does_not_block_stop(folder, monkeypatch):
    folder.mkdir(parents=True)
    (folder / "trial.json").write_bytes(b"prior segment")
    obs = _FakeObserver()

    def grab(n):
        if n >= 3:
            obs.set_stop("global_stop")
        return np.zeros((64, 64, 3), np.uint8)

    harness = _FakeHarness(monkeypatch, grab_hook=grab, forbid_input_import=True)
    patrol_assist.run_manual(_argv(), observer=obs)
    assert harness.grab_count == 3 and obs.decisions
    assert obs.of_kind("recording_error") == [dict(reason="recording_failed")]
    final, = obs.of_kind("final")
    assert final["reason"] == "global_stop" and final["recording"]["failed"]
    assert (folder / "trial.json").read_bytes() == b"prior segment"
    assert not list(folder.glob("*.jpg"))


@pytest.mark.parametrize("mode,trigger", [("normal", "c"), ("high", "v")])
def test_actual_assist_macro_is_sampled_and_viewable(folder, monkeypatch, mode, trigger):
    harness = _FakeHarness(monkeypatch, frame_shape=(96, 128, 3))
    obs = _FakeObserver()
    args = _argv("strikes", "--jump-macros", "--disable-buff", "haste",
                 "--disable-buff", "booster", execute=True)
    worker = Thread(target=patrol_assist.run_manual, args=(args,), kwargs=dict(observer=obs), daemon=True)
    worker.start()
    try:
        assert _wait_until(lambda: obs.of_kind("manual") and harness.grab_count >= 5, timeout=4)
        harness.key_states[harness.key_map[trigger]] = True
        assert _wait_until(lambda: obs.of_kind("assist"), timeout=3)
        harness.key_states[harness.key_map[trigger]] = False
        assert _wait_until(lambda: list(folder.glob("strike_*.jpg")), timeout=3)
    finally:
        obs.set_stop("paused")
        worker.join(timeout=4)
    assert not worker.is_alive()
    assert not obs.of_kind("final")[0]["recording"]["failed"]
    manifest = json.loads((folder / "trial.json").read_text(encoding="utf8"))
    assert manifest["manual"] and manifest["strike_samples"]
    assert not manifest["pending_actions"]
    fired, = (r for r in iter_trial_rows(folder / "trial.json") if r.get("sent"))
    assert fired["sent"] == "macro_" + mode and fired["actions"][0]["attack_pressed"]
    assert manifest["stats"]["jump_combo"][mode + "_attack"] == 1
    assert fired["jump_press_time"] <= fired["attack_press_time"] == fired["press_time"] <= fired["time"]
    assert fired["samples"]
    source = ReviewSource(folder)
    frames = [f for clip in source.clips for f in source.read_clip(clip["id"])["frames"]]
    assert any(f.get("image", "").startswith("strike_") and
               source.read_image_bytes(f).startswith(b"\xff\xd8") for f in frames)
