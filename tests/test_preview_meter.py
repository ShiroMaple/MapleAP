"""Count from the preview's own frames with no window, keyboard or controller."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.context import context
from src.earnings import history
from src.earnings.report import clean_report, role_key
from src.gui import patrol_preview_meter as meter, patrol_window
from src.gui.patrol_efficiency import text
from tests.test_earnings_session import profile, wait_for
from tests.test_earnings_reader import _hud, _inventory
from tests.test_patrol_window import env, _cleanup, _make_window


@pytest.fixture(params=["win32", "darwin"])
def preview(qapp, env, profile, monkeypatch, request):
    clock = [10.]
    monkeypatch.setattr(meter, "sys", SimpleNamespace(platform=request.param))
    monkeypatch.setattr(meter, "monotonic", lambda: clock[0])
    monkeypatch.setattr(patrol_window, "monotonic", lambda: clock[0])
    real = meter.RunAccounting
    monkeypatch.setattr(meter, "RunAccounting", lambda *a, **kw: real(*a, clock=lambda: clock[0], **kw))
    monkeypatch.setattr(context, "window_handle", 12)
    win, worker, source = _make_window(env)
    win.timer.stop()
    win._identity = SimpleNamespace(matched=True, character="local_example", name="PRIVATE", job_text="job", job="test", poses_ready=True)
    page = win.dashboard.efficiency
    win.dashboard.tabs.setCurrentIndex(2)
    win.show()
    qapp.processEvents()
    image = _hud(profile["earnings"])

    def tick(t, *, expect=True, frame=None):
        clock[0] = t
        session = win.preview_meter.session
        count = session.stats["reads"] + session.stats["reused"] if session else 0
        context.latest_frame = image if frame is None else frame
        context.latest_frame_monotonic, context.latest_frame_seq = t, context.latest_frame_seq + 1
        win._tick()
        if expect and session:
            wait_for(lambda: session.stats["reads"] + session.stats["reused"] > count)

    try:
        yield SimpleNamespace(win=win, worker=worker, source=source, page=page, meter=win.preview_meter,
                              tick=tick, clock=clock, image=image)
    finally:
        _cleanup(win, worker)
        assert not worker.starts


def test_meter_explicit_opt_in_never_starts_or_restarts_preview(preview):
    p = preview
    assert not p.page.meter.isHidden() and not p.page.meter.isEnabled()
    p.meter.toggle()
    assert p.meter.session is None and p.source.started == 0
    p.win.capture.click()
    p.tick(11.)
    assert p.meter.session is None
    p.page.meter.click()
    account = p.meter.session
    assert p.source.started == 1 and account and not p.page.meter_pause.isHidden()
    assert p.win.dashboard.caption.text().endswith(text("dry"))
    assert p.win.dashboard.decision.text() == text("preview_timer")
    p.tick(12.)
    for i in range(30):
        p.win._tick()
    p.tick(13., expect=False)
    assert account.stats["prepared"] == 1
    p.tick(14.)
    p.clock[0] = 15.
    p.page.meter_pause.click()
    assert p.win.dashboard.decision.text() == text("preview_paused")
    p.tick(22., expect=False)
    assert account.stats["prepared"] == 2 and p.meter.paused
    p.clock[0] = 25.
    p.page.meter_pause.click()
    p.tick(26.)
    p.tick(28.)
    p.page.meter.click()
    assert p.source.started == 1 and not p.source.stopped and p.source.running
    assert not p.meter.session and p.page.meter_pause.isHidden() and p.page.details.isHidden()
    assert p.win.dashboard.decision.text() != text("preview_timer")
    report = p.page.report
    assert report["mode"] == "preview" and not report["execute"] and report["final"]
    assert report["role_key"] == role_key(p.win.profile, "local_example")
    # 12–15 and 26–28. At resume (25) the last frame (22) was already stale.
    assert report["earnings"]["active_sec"] == 5.
    assert report["earnings"]["exp"] == 243789
    assert account.stats["prepared"] == 4 and not account._worker.is_alive()
    assert history.recent(history.directory(), p.win.profile) == [(report, {})]
    assert clean_report(report, public=True) is None
    assert clean_report(dict(report, execute=True)) is None
    assert clean_report(dict(report, profile="unknown")) is None
    assert "PRIVATE" not in str(report)


@pytest.mark.parametrize("event", ["window", "stop", "profile", "disable", "role", "shape", "worker", "close"])
def test_meter_stops_at_session_boundaries(preview, event):
    p = preview
    p.win.capture.click()
    p.page.meter.click()
    account = p.meter.session
    p.tick(11.)
    p.tick(13.)
    if event == "window":
        context.window_handle += 1
        p.tick(15., expect=False)
    elif event == "stop":
        p.win._stop_all()
    elif event == "disable":
        p.win.record_rates.setChecked(False)
        assert not p.page.report and p.page.meter.isHidden()
    elif event == "profile":
        p.win._request_profile("mscw_modern")
    elif event == "role":
        p.meter.identify(SimpleNamespace(matched=True, character="different"))
    elif event == "shape":
        p.tick(15., expect=False, frame=p.image[:-1])
    elif event == "worker":
        p.worker.busy = True
        p.win._sync()
    else:
        p.win.close()
    assert not p.meter.session and account.saved
    assert len(history.recent(history.directory(), p.win.profile)) == 1
    assert not account._worker.is_alive()


def test_meter_discards_unverified_gaps_and_empty_runs(preview):
    p = preview
    p.win.capture.click()
    p.page.meter.click()
    p.tick(11.)
    p.meter.identify(None)
    p.tick(13., expect=False)
    assert p.meter.unverified
    p.meter.identify(p.win._identity)
    p.tick(14.)
    p.clock[0] = 18.
    p.win._tick()
    assert p.meter.missing
    p.tick(19.)
    assert not p.meter.missing
    p.win.capture.click()
    assert not p.meter.session and not p.source.running
    assert not history.recent(history.directory(), p.win.profile)
    assert text("preview_empty") in p.win.dashboard.history.toPlainText()


def test_meter_reads_only_native_preview_frames_and_accounts_for_a_relocated_wallet(preview, profile):
    p = preview
    p.win.capture.click()
    p.page.meter.click()
    account = p.meter.session
    assert account and account._worker.is_alive()
    assert p.source.started == 1
    p.win._tick()
    p.win._tick()
    assert p.win.dashboard.history.toPlainText().count(text("preview_wait")) == 1
    assert p.meter.missing and account.stats["prepared"] == 0
    for i, balance in enumerate(["1,234,567", "1,234,567", "1,234,589", "1,234,589"]):
        frame = _inventory(profile["earnings"], balance, offset=(-60+i, -52), comma_width=4)
        p.tick(11+i*2, frame=frame)
    assert not p.meter.missing
    p.page.meter.click()
    assert p.source.started == 1 and p.source.running and not p.worker.starts
    assert not account._worker.is_alive()
    assert p.page.report["reader"]["wallet_status"] == "read"
    assert p.page.report["earnings"]["meso_change"] == 22
    assert p.page.report["earnings"]["exp"] == 243789
    assert p.page.report["mode"] == "preview" and not p.page.report["execute"]


def test_meter_refuses_a_scaled_frame_and_tells_the_user(preview):
    p = preview
    p.win.capture.click()
    p.page.meter.click()
    account = p.meter.session
    p.tick(11., expect=False, frame=p.image[:-1].copy())
    assert p.meter.session is None and not account.stats["prepared"]
    assert text("preview_shape") in p.win.dashboard.history.toPlainText()
    assert not history.recent(history.directory(), p.win.profile)


@pytest.mark.parametrize("platform,layout", [
    ("linux", "mscw_modern"), ("linux", "mscw_classic"),
])
def test_meter_never_applies_an_unsupported_layout(qapp, env, monkeypatch, platform, layout):
    monkeypatch.setattr(meter, "sys", SimpleNamespace(platform=platform))
    start = Mock(side_effect=AssertionError("must reject before opening a reader"))
    monkeypatch.setattr(meter, "RunAccounting", start)
    win, worker, source = _make_window(env, layout)
    try:
        win.capture.click()
        assert not win.dashboard.efficiency.meter.isVisible()
        win.preview_meter.toggle()
        start.assert_not_called()
        assert not worker.starts
    finally:
        _cleanup(win, worker)
