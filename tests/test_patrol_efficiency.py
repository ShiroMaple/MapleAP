"""Offscreen rates, history and settings. No controller or capture is ever constructed."""
import pytest

from src.core.i18n import i18n
from src.earnings.history import save_report, save_items
from src.earnings.ledger import EarningsLedger
from src.earnings.report import clean_report
from src.gui import patrol_efficiency_history as records
from src.gui.patrol_efficiency import EfficiencyPanel, duration, rate_series, text
from src.gui.patrol_theme import MAPLE, MOON, JOURNAL, JOURNAL_NIGHT
from src.gui.qt_compat import QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX
from tests.test_patrol_window import _make_window, _cleanup, env


def sample(i=1, *, role="a", mode="patrol"):
    ledger = EarningsLedger()
    for t in range(0, 125, 5):
        ledger.observe(t, level=65, exp=5000+t*i, exp_percent=5+t*i/100, meso=1000+t, source="manual")
    return clean_report(dict(schema=1, version="0.27.0", id=f"{i:032x}", profile="mscw_classic",
            role_key=role*32 if role else None, started_at=100000+i*1000, mode=mode, execute=True,
            final=True, earnings=ledger.snapshot(120), combat=dict(sent=9, planned=11, hp_drop=2, pending=1),
            activity=dict(version=1, decisions=240, executions=230, located_pct=98.5, observed_sec=120,
                          combat_sec=30, wait_sec=30, patrol_sec=60, hp_sent=2, hp_requests=3, hp_consumed=None,
                          first_press_n=5, first_press_p50_ms=354, first_press_p95_ms=590),
            reader=dict(enabled=True, reads=25, skipped_load=1, read_mean_ms=.052)))


@pytest.mark.parametrize("lang", ["zh_CN", "zh_TW", "en_US"])
def test_wallet_explains_missing_unreadable_and_pending_samples(qapp, monkeypatch, lang):
    monkeypatch.setattr(i18n, "current_language", lang)
    view = EfficiencyPanel()
    try:
        view.resize(765, 321)
        view.apply_theme(MAPLE)
        view.show()
        report = sample()
        report["earnings"].update(meso=None, meso_change=None, meso_per_hour=None)
        for reason in ("inventory", "field", "digit", "hud", "shape", "read"):
            if reason == "shape":
                report["reader"].update(skipped_shape=1, prepared=0, wallet_status=None)
            else:
                report["reader"]["wallet_status"] = reason
            view.present(report)
            qapp.processEvents()
            assert view.cash.b.toolTip() == text("wallet_"+reason)
            assert view.cash.number.text() == "—"
    finally:
        view.close()


def test_time_series_breaks_at_missing_points_and_explicit_gaps():
    points = [dict(t=t, exp_gain=x, gap=gap) for t,x,gap in [
        (0, 0, False), (2, 5, False), (4, None, False), (12, 105, False),
        (16, 115, False), (18, 117, True), (20, 118, False)]]
    assert rate_series(points, "exp_gain") == [[(2,9000.)], [(16,9000.)], [(20,1800.)]]
    assert duration(3700) == "1:01:40" and duration(None) == "—"


@pytest.mark.parametrize("lang", ["zh_CN", "zh_TW", "en_US"])
@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT])
def test_panel_themes_and_detail_toggle(qapp, monkeypatch, lang, theme):
    monkeypatch.setattr(i18n, "current_language", lang)
    view = EfficiencyPanel()
    try:
        view.resize(765, 321)
        view.apply_theme(theme)
        before = view.minimumSizeHint()
        view.show()
        view.present(sample())
        qapp.processEvents()
        assert duration(120) in view.status.text()
        assert view.xp.bar.value() == 620 and view.cash.bar.value() == 10000
        assert view.xp.chart.segments
        assert view.details.text() == text("fight_tab")
        view.details.click()
        qapp.processEvents()
        assert view.xp.isHidden() and view.cash.isHidden()
        assert view.details.text() == text("earn_tab")
        assert view.activity.metrics[0][1].text() == "4.5"
        assert view.activity.metrics[3][1].text() == "98.5%"
        assert view.activity.table[1][3].text() == "—"
        assert len(view.activity.timeline.parts) == 6
        assert sum(p[0] for p in view.activity.timeline.parts) == 1.
        assert not view.grab().isNull()
        view.resize(390, 200)
        qapp.processEvents()
        assert view.minimumSizeHint() == before
        for widget in view.findChildren(W.QWidget):
            px = widget.font().pixelSize()
            assert px < 0 or px >= MIN_UI_FONT_PX
        view.present(None)
        assert view.note.text() == text("insufficient")
        view.details.click()
        assert not view.xp.isHidden() and view.activity.isHidden()
        assert view.cash.number.text() == "—" and not view.xp.chart.segments
    finally:
        view.close()


@pytest.mark.parametrize("profile,calibrate", [("mscw_classic", True), ("mscw_modern", True), ("classic_cn", True)])
def test_session_bound_to_selected_profile_and_disabled_tracking(qapp, env, monkeypatch, profile, calibrate):
    monkeypatch.delenv("MAPLEAP_EFFICIENCY", raising=False)
    win, transport, _ = _make_window(env, profile)
    try:
        win.timer.stop()
        assert transport.track_efficiency is True
        assert win.wallet_action.isVisible() == calibrate
        card = win.dashboard.efficiency
        assert card is win.dashboard.tabs.widget(2)
        win._packet(dict(kind="efficiency", report=dict(sample(), profile="other")))
        assert card.report is None
        win._packet(dict(kind="efficiency", report=dict(sample(), profile=profile), saved=True))
        assert card.report and "private" not in str(card.report)
        win.record_rates.setChecked(False)
        assert not transport.track_efficiency and card.report is None
        win._packet(dict(kind="efficiency", report=dict(sample(), profile=profile), saved=True))
        assert card.report is None
        assert not transport.starts
    finally:
        _cleanup(win, transport)


def test_history_grouping_follows_role_and_mode_only(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    monkeypatch.setattr(records, "run_task", lambda generation, run, done:done(generation, run(), ""))
    data = [sample(1), sample(2, role="b"), sample(3, mode="stationary"), sample(4, role=None), sample(5)]
    for result in data:
        save_report(tmp_path, result)
    save_items(tmp_path, data[0], dict(meso_change=810, consumables=[dict(name="TEST", quantity=3, unit_price=2)]))
    win = records.HistoryDialog(None, "mscw_classic", root=tmp_path)
    try:
        win.show()
        qapp.processEvents()
        assert len(win.rows) == 5
        assert records._stamp(data[0]["started_at"]) in win.info.text()
        assert records._stamp(data[1]["started_at"]) not in win.info.text()
        win.filter.setCurrentIndex(win.filter.findData("b"*32))
        assert len(win.rows) == 1 and win.panel.report == data[1]
        assert text("vs") not in win.info.text()
        win.filter.setCurrentIndex(win.filter.findData("?"))
        assert len(win.rows) == 1 and win.panel.report == data[3]
        assert text("unassigned") in win.info.text()
        win.filter.setCurrentIndex(win.filter.findData("a"*32))
        assert len(win.rows) == 3
        win.table.setCurrentCell(2, 0)
        assert win.panel.adjusted["net_estimate"] == 804
        assert len(win.panel.cash.chart.parts) == 3
        win._analysed(win.generation, (data[1]["id"], "duplicate"), None)
        assert win.panel.report == data[1] and win.info.text() == text("duplicate")
        assert win.filter.currentIndex() == 0
        win.reload()
        assert win.panel.report == data[1]
    finally:
        win.reject()


def test_history_close_cancels_pending_import(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "run_task", lambda *args: None)
    dialog = records.HistoryDialog(None, "mscw_classic", root=tmp_path)
    try:
        dialog.show()
        dialog.analyze(tmp_path)
        qapp.processEvents()
        assert dialog.close_button.isVisible() and dialog.close_button.isEnabled()
        assert not dialog.job.is_set()
        dialog.close_button.click()
        assert not dialog.isVisible() and dialog.job.is_set()
    finally:
        dialog.reject()


def test_corrupt_settlement_prevents_edit_and_keeps_report(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "run_task", lambda generation, run, done:done(generation, run(), ""))
    data = sample()
    path = save_report(tmp_path, data)
    path.with_suffix(".items.json").write_text("{", encoding="utf8")
    dialog = records.HistoryDialog(None, "mscw_classic", root=tmp_path)
    try:
        assert dialog.rows[0][1] is None and not dialog.edit.isEnabled()
        assert dialog.panel.report == data
        assert dialog.info.text() == text("read_error")
    finally:
        dialog.reject()
