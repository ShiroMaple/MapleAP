"""Run review is opt-in and does not own the focus or actuator."""
from types import SimpleNamespace
from time import monotonic

import numpy as np
import pytest

from src.gui.patrol_evidence import view_for
from src.gui.patrol_review import ReviewDialog
from src.gui.patrol_window import PatrolWindow
from src.gui.qt_compat import QtCore, QtWidgets as W
from src.gui.theme import _ensure_offscreen_fonts
from src.replay.run_review import RunReview
from tools.patrol_worker import PatrolObserver


def session(output, observer=None, *, enabled=True, no_tail=False, show=False):
    args = SimpleNamespace(incident_clips=enabled, no_tail=no_tail, show_evidence=show, output=output)
    actor = SimpleNamespace(hp_min=22, cfg=SimpleNamespace(grace=.28))
    combat = dict(attack_reach_x=58, attack_reach_up=24, attack_reach_down=12)
    return RunReview(args, dict(combat=combat), actor, observer)


def publish(review):
    pipe = SimpleNamespace(origin_offset=17, direct=[dict(box=[99, 30, 128, 60])])
    for n in range(1, 8):
        img = np.full((95, 190, 3), 18+n, dtype=np.uint8)
        at = 2+n/10
        row = dict(position=[61, 60], facing="right", side="left", frame=n, time=at,
                   platform=dict(left=15, right=122, x=61, feet=62), hp=74,
                   target_dx=51, target_dy=-4, action="attack", reason="direct")
        if review.clips:
            review.clips.capture(n, at, img)
            if n == 4:
                assert review.clips.mark()
        review.decision(pipe, row, img)
        if review.clips:
            review.clips.execution(dict(row, sent="attack", press_time=at+.03))
    return row


@pytest.mark.parametrize("enabled,no_tail", [(False, False), (True, True)])
def test_recording_permission_is_independent_of_view(tmp_path, enabled, no_tail):
    obs = PatrolObserver()
    review = session(tmp_path, obs, enabled=enabled, no_tail=no_tail, show=True)
    row = publish(review)
    assert review.clips is None and review.finish("paused", {}) is None
    assert not list(tmp_path.iterdir())
    data = view_for(row["_review"])["decision"]["overlay"]
    assert data["target"] == [112, 39] and data["origin"] == [61, 43]
    assert data["targets"] == [[99, 30, 128, 60]]
    assert data["reach"] == [58, 24, 12]
    assert obs._handle_line(b"evidence_off")
    assert "_review" not in publish(review)
    assert obs._handle_line(b"review_mark") and not obs._events[-1]["queued"]
    assert obs._reason is obs._last_ping is None


def test_latest_frame_carries_only_its_own_overlay(tmp_path):
    obs = PatrolObserver(preview_interval=0., encoder=str)
    review = session(tmp_path, obs, enabled=False, show=True)
    row = publish(review)
    obs.decision(row, "prior")
    obs.decision({"frame": 8}, "next")
    obs.start()
    try:
        with obs._tx_cv:
            assert obs._tx_cv.wait_for(lambda: obs._preview_msg is not None, timeout=2)
            assert obs._preview_msg == dict(kind="preview", jpeg="next")
            obs._preview_msg = None
        obs.decision(row, "fresh")
        with obs._tx_cv:
            assert obs._tx_cv.wait_for(lambda: obs._preview_msg is not None, timeout=2)
            assert obs._preview_msg["jpeg"] == "fresh"
            assert obs._preview_msg["review"]["decision"]["frame"] == 7
            assert "_review" not in obs._decisions[-1]["row"]
    finally:
        obs.close()


def _wait(qapp, ready):
    deadline = monotonic()+5
    while monotonic() < deadline and not ready():
        qapp.processEvents()
        QtCore.QThread.msleep(5)
    assert ready()


def test_replay_bookmark_image_and_event_navigation(qapp, tmp_path):
    _ensure_offscreen_fonts(qapp)
    review = session(tmp_path)
    publish(review)
    stats = review.finish("paused", {})
    assert stats["clips"] and not stats["errors"]
    window = ReviewDialog(None, tmp_path)
    try:
        window.resize(650, 440)
        window.show()
        _wait(qapp, lambda: bool(window.frames))
        assert window.time.geometry().right() < window.scrub.geometry().left()
        assert window.scrub.width() > 40
        assert window.screen.evidence and window.screen._frame.width() == 190
        event = window.events.findData(4)
        assert event > 0
        window.jump(event)
        assert window.frames[window.scrub.value()]["frame"] == 4
        assert window.screen.evidence["decision"]["frame"] == 4
        assert window.receipt.toolTip() == "attack"
        window.next.click()
        assert window.frames[window.scrub.value()]["frame"] == 5
        window.layers.setChecked(False)
        assert not window.screen.evidence
        window.previous.click()
        window.play.click()
        assert window.timer.isActive()
        window.pause()
        assert not window.timer.isActive()
        for btn in (window.play, window.next, window.previous, window.open, window.close_button):
            assert window.rect().contains(btn.mapTo(window, btn.rect().bottomRight()))
        window.load(tmp_path / "missing")
        _wait(qapp, lambda: not window.frames and window.footer.text())
        assert window.screen._frame is None and not window.screen.evidence
        window.close_button.click()
        assert not window.isVisible() and not window.timer.isActive()
    finally:
        window.reject()


def test_console_no_tail_and_recording_controls(qapp):
    main = PatrolWindow("mscw_classic")
    main.timer.stop()
    try:
        assert not main.actions_menu["record_incidents"].isChecked()
        assert main._review_args([]) == []
        main.actions_menu["record_incidents"].setChecked(True)
        main.dashboard.layers.click()
        assert main._review_args([]) == ["--incident-clips", "--show-evidence"]
        assert main._review_args(["--no-tail"]) == ["--no-tail", "--show-evidence"]
        assert not main._recording_clips
        assert main.dashboard.layers.isChecked()
        assert main.actions_menu["show_evidence"].isChecked()
        assert view_for(dict(size=[True, 5])) is None
    finally:
        main.close()
