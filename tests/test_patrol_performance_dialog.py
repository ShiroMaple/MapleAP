"""Offscreen performance UI tests. Every selection dialog and benchmark job is local."""
from pathlib import Path
from threading import Event, get_ident
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.i18n import i18n
from src.core.patrol_performance import PRESETS, offline_request, preset
from src.gui import patrol_performance_dialog as view
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtCore, QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme


def wait_for(qapp, predicate, *, timeout=4.):
    end = monotonic() + timeout
    pause = Event()
    while monotonic() < end:
        qapp.processEvents()
        if predicate():
            return
        pause.wait(.002)
    pytest.fail("Timed out waiting for the offline benchmark")


def report(source="recording"):
    results = {name: dict(p50_ms=value * .8, p95_ms=value, p99_ms=value * 1.4,
                          cpu_ms=value * 4, preview_ms=2., encode_ms=3.)
               for name, value in zip(PRESETS, (13.5, 18.4, 9.2))}
    return dict(cancelled=False, recommended="performance", source=source,
                samples=24, source_frames=4 if source == "recording" else 1,
                results=results, reason="latency")


@pytest.fixture
def make(qapp, monkeypatch):
    # Match the launcher, including the font setup for Windows' offscreen Qt.
    apply_dark_theme(qapp)
    opened = []

    def build(*, current="balanced", source=None, theme=MAPLE, language="zh_CN"):
        monkeypatch.setattr(i18n, "current_language", language)
        parent = W.QWidget()
        parent.appearance = SimpleNamespace(theme=theme)
        win = view.PerformanceDialog(parent, current, source)
        opened.append((parent, win))
        win.show()
        qapp.processEvents()
        return win

    yield build
    for parent, win in opened:
        win.close()
        parent.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("language,theme", [
    ("zh_CN", MAPLE), ("zh_TW", JOURNAL), ("en_US", MOON), ("en_US", JOURNAL_NIGHT),
])
def test_appearance_labels_and_font_floor(make, qapp, language, theme):
    dlg = make(theme=theme, language=language)
    assert dlg.source is None and dlg.source_label.text() == view.label("synthetic")
    assert dlg.windowTitle() == view.label("title") and dlg.cards["balanced"].radio.isChecked()
    assert not dlg.synthetic.isVisible() and not dlg.report
    assert all(card.value.text() == "—" for card in dlg.cards.values())
    assert theme.desk in dlg.styleSheet()
    assert set(dlg.cards) == set(PRESETS)
    for widget in dlg.findChildren(W.QWidget):
        if widget.isVisible() and isinstance(widget, (W.QLabel, W.QPushButton, W.QRadioButton)):
            assert widget.font().pixelSize() >= MIN_UI_FONT_PX
    assert dlg.minimumSizeHint().width() <= 808
    assert dlg.minimumSizeHint().height() <= 620
    for card in dlg.cards.values():
        assert card.isVisible() and dlg.rect().contains(card.geometry())
    assert not dlg.grab().isNull()


def test_draft_only_committed_by_explicit_apply(make):
    dlg = make(current="low")
    dlg.cards["performance"].radio.click()
    assert dlg.selected == "low"
    dlg.close_button.click()
    assert dlg.result() == W.QDialog.DialogCode.Rejected and dlg.selected == "low"

    second = make(current="unknown")
    assert second.selected == "balanced"
    second.cards["low"].radio.click()
    assert second.selected == "balanced"
    second.apply_button.click()
    assert second.result() == W.QDialog.DialogCode.Accepted and second.selected == "low"


def test_local_source_switch_resets_comparison_and_keeps_cancelled_picker(make, qapp, monkeypatch, tmp_path):
    selected = tmp_path / ("test" * 39 + ".png")
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *_: (str(selected), "PNG"))
    monkeypatch.setattr(W.QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    monkeypatch.setattr(view, "benchmark", lambda *_args, **_opts: report("synthetic"))
    dlg = make()
    dlg.run_button.click()
    wait_for(qapp, lambda: dlg.report is not None)
    dlg.image.click()
    qapp.processEvents()
    assert dlg.source == selected and dlg.synthetic.isVisible()
    assert dlg.source_label.text() != selected.name and dlg.source_label.text().endswith(".png")
    assert dlg.report is None and dlg.progress.value() == 0
    assert all(card.value.text() == "—" and not card.badge.isVisible() for card in dlg.cards.values())
    dlg.folder.click()
    assert dlg.source == tmp_path
    monkeypatch.setattr(W.QFileDialog, "getExistingDirectory", lambda *_: "")
    dlg.folder.click()
    assert dlg.source == tmp_path
    dlg.run_button.click()
    wait_for(qapp, lambda: dlg.report is not None)
    assert view.label("fallback") in dlg.status.text()
    dlg.synthetic.click()
    assert dlg.source is None and not dlg.synthetic.isVisible() and dlg.report is None


def test_background_progress_responsive_and_suggestion_never_auto_applies(make, qapp, monkeypatch, tmp_path):
    done, entered = Event(), Event()
    worker_info = []

    def fake(source, *, cancel, progress):
        worker_info.append((get_ident(), source))
        progress(1, 3)
        entered.set()
        assert done.wait(3)
        progress(3, 3)
        return report()

    monkeypatch.setattr(view, "benchmark", fake)
    dlg = make(source=tmp_path)
    try:
        dlg.run_button.click()
        wait_for(qapp, lambda: entered.is_set() and dlg.progress.value() == 1)
        assert worker_info[0][0] != get_ident() and worker_info[0][1] == Path(tmp_path)
        assert not dlg.apply_button.isEnabled() and not dlg.folder.isEnabled() and not dlg.image.isEnabled()
        assert dlg.run_button.isEnabled() and dlg.run_button.text() == view.label("stop")
        dlg.apply_button.click()
        assert dlg.isVisible()
    finally:
        done.set()
    wait_for(qapp, lambda: dlg.report is not None)
    assert dlg.progress.value() == dlg.progress.maximum()
    assert dlg.selected == "balanced" and dlg.cards["balanced"].radio.isChecked()
    assert dlg.cards["performance"].badge.isVisible() and not dlg.cards["balanced"].badge.isVisible()
    assert dlg.cards["performance"].value.text() == "9.2 ms"
    assert dlg.cards["low"].bar.value() > dlg.cards["performance"].bar.value()
    assert dlg.apply_button.isEnabled() and dlg.run_button.text() == view.label("again")
    dlg.cards["performance"].radio.click()
    dlg.apply_button.click()
    assert dlg.selected == "performance" and dlg.result() == W.QDialog.DialogCode.Accepted


@pytest.mark.parametrize("close", [False, True])
def test_cancel_or_close_during_check_ignores_a_late_success(make, qapp, monkeypatch, close):
    entered, completed = Event(), Event()

    def fake(source, *, cancel, progress):
        entered.set()
        assert cancel.wait(3)
        progress(10, 10)
        completed.set()
        return report()

    monkeypatch.setattr(view, "benchmark", fake)
    dlg = make(current="low")
    dlg.run_button.click()
    wait_for(qapp, entered.is_set)
    if close:
        dlg.close()
    else:
        dlg.run_button.click()
    wait_for(qapp, lambda: completed.is_set() and dlg._cancel is None)
    assert not dlg.report and dlg.selected == "low" and dlg.progress.value() == 0
    assert not dlg.cards["performance"].badge.isVisible()
    assert dlg.result() == W.QDialog.DialogCode.Rejected
    if not close:
        assert dlg.isVisible() and dlg.status.text() == view.label("cancelled")
        assert dlg.apply_button.isEnabled() and dlg.run_button.isEnabled()
        monkeypatch.setattr(view, "benchmark", lambda *_args, **_opts: report("synthetic"))
        dlg.run_button.click()
        wait_for(qapp, lambda: dlg.report is not None)
        dlg._signals.result.emit(1, None)
        qapp.processEvents()
        assert dlg.report and dlg.selected == "low"


def test_errors_are_readable_without_echoing_local_paths(make, qapp, monkeypatch):
    def faulty(*_args, **_opts):
        raise ValueError("PRIVATE_IMAGE_PATH")

    monkeypatch.setattr(view, "benchmark", faulty)
    dlg = make()
    dlg.run_button.click()
    wait_for(qapp, lambda: dlg._cancel is None)
    assert not dlg.report and dlg.status.property("error") is True
    assert dlg.status.text() == view.label("failed") and "PRIVATE_IMAGE_PATH" not in dlg.status.text()
    assert dlg.run_button.isEnabled() and dlg.apply_button.isEnabled()


def test_real_small_sample_comparison_with_no_side_effects(make, qapp, tmp_path):
    file = tmp_path / "本机图.png"
    ok, data = cv2.imencode(".png", np.zeros((100, 170, 3), dtype=np.uint8))
    assert ok
    file.write_bytes(data.tobytes())
    before = cv2.getNumThreads()
    dlg = make(source=file, language="en_US")
    dlg.run_button.click()
    wait_for(qapp, lambda: dlg._cancel is None, timeout=12.)
    assert dlg.report and dlg.report["source"] == "image" and dlg.report["source_frames"] == 1
    assert dlg.report["samples"] == 100 and dlg.progress.maximum() == dlg.progress.value() == 300
    assert "1 frame" in dlg.status.text()
    assert dlg.report["isolated"] and view.label("isolated") in dlg.status.text()
    for name, row in dlg.report["results"].items():
        card = dlg.cards[name]
        assert 0 <= row["opencv_threads"] <= preset(name).opencv_threads
        assert card.fields["threads"].text() == f"{preset(name).vision_workers} / {row['opencv_threads']}"
        assert set(card.cells) == {"match", "preview", "encode"}
        for stage, cells in card.cells.items():
            assert set(cells) == {"p50_ms", "p95_ms", "p99_ms"}
            for q, cell in cells.items():
                assert cell.isVisible() and cell.text() != "—"
                assert cell.toolTip() == f"{row['stages'][stage][q]:.3f} ms"
                assert card.rect().contains(cell.geometry())
    assert all(dlg.cards[k].value.text().endswith(" ms") for k in PRESETS)
    assert dlg.selected == "balanced" and dlg.result() == W.QDialog.DialogCode.Rejected
    assert [p.name for p in tmp_path.iterdir()] == [file.name]
    assert file.read_bytes() == data.tobytes() and cv2.getNumThreads() == before


def test_real_process_cancel_terminates_and_reaps_child(qapp, monkeypatch):
    processes = []
    before = cv2.getNumThreads()

    class Child(QtCore.QProcess):
        def start(self, program, arguments):
            processes.append(self)
            super().start(program, arguments)

    monkeypatch.setattr(QtCore, "QProcess", Child)
    cancel = Event()
    progress = []

    def stop(done, total):
        progress.append((done, total))
        cancel.set()

    out = view._isolated(offline_request(None, 120), cancel, stop)
    assert out == {"cancelled": True} and progress == [(0, 360)]
    assert len(processes) == 1 and processes[0].state() == Child.ProcessState.NotRunning
    assert processes[0].processId() == 0 and cv2.getNumThreads() == before


def test_pipe_unavailable_uses_explicit_shared_cap_note_and_distinct_stage_rows(make, qapp, monkeypatch):
    monkeypatch.setattr(view, "_isolated", lambda *_: None)
    data = report("synthetic")
    for row in data["results"].values():
        row.update(opencv_threads=14, stages={
            "match": dict(p50_ms=1., p95_ms=2., p99_ms=3.),
            "preview": dict(p50_ms=4., p95_ms=5., p99_ms=6.),
            "encode": dict(p50_ms=7., p95_ms=8., p99_ms=9.)})
    monkeypatch.setattr(view, "_local", lambda *_, **__: data)
    dlg = make(language="zh_TW", theme=JOURNAL_NIGHT)
    dlg.run_button.click()
    wait_for(qapp, lambda: dlg._cancel is None)
    assert dlg.report and view.label("shared") in dlg.status.text()
    card = dlg.cards["balanced"]
    assert card.fields["threads"].text().endswith("/ 14")
    assert [cell.text() for cells in card.cells.values() for cell in cells.values()] == [
        f"{i}.00" for i in range(1, 10)]
    assert not dlg.result()
    dlg._set_source(None)
    assert all(cell.text() == "—" and not cell.toolTip() for cells in card.cells.values() for cell in cells.values())
    assert card.fields["threads"].text().endswith("/ 8")
