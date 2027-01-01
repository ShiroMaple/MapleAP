"""VerdictBar offscreen navigation, visual invariants and exact-frame edits."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.core.i18n import i18n
from src.gui import patrol_verdict as ui
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from src.replay.verdicts import load_verdicts
from src.telemetry.combat_review import review_recording
from tests.test_verdicts import recording


def data(path):
    result = recording(path)
    result["summary"].update(hp_drop=1, action_only=1)
    result["attacks"][0].update(status="hp_drop", reason="measured_drop", track_id=1,
                                hp_before=.83, hp_after=.57, elapsed_ms=350., evidence_frame=9)
    return result


@pytest.fixture
def make(qapp, monkeypatch):
    apply_dark_theme(qapp)
    opened = []

    def build(theme=MAPLE, lang="zh_CN", width=610):
        monkeypatch.setattr(i18n, "current_language", lang)
        parent = W.QWidget()
        parent.appearance = SimpleNamespace(theme=theme)
        dialog = W.QDialog(parent)
        layout = W.QVBoxLayout(dialog)
        bar = ui.VerdictBar(dialog)
        layout.addWidget(bar)
        dialog.resize(width, 95)
        dialog.show()
        qapp.processEvents()
        opened.append((parent, dialog))
        return bar

    yield build
    for parent, dialog in opened:
        dialog.close()
        parent.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("theme,lang,width", [
    (MAPLE, "zh_CN", 645), (MOON, "en_US", 610),
    (JOURNAL, "zh_TW", 645), (JOURNAL_NIGHT, "en_US", 980),
])
def test_small_and_large_widths_clear_labels_and_font_floor(make, qapp, tmp_path, theme, lang, width):
    bar = make(theme, lang, width)
    assert not bar.isVisible()
    bar.bind(tmp_path, data(tmp_path))
    bar.select(7)
    qapp.processEvents()
    assert bar.isVisible() and theme.panel in bar.styleSheet()
    assert bar.minimumSizeHint().width() <= 575
    assert bar.minimumSizeHint().height() <= 99
    assert bar.buttons["unknown"].text() == ui._text("unknown")
    assert ui._text("hp_drop") in bar.observed.text() and "83.0%" in bar.observed.text()
    assert not bar.buttons["clear"].isEnabled() and not any(b.isChecked() for b in bar.buttons.values())
    controls = bar.findChildren(W.QLabel) + bar.findChildren(W.QPushButton)
    assert all(widget.font().pixelSize() >= MIN_UI_FONT_PX for widget in controls)
    assert all(bar.rect().contains(widget.geometry()) for widget in controls)
    assert not bar.grab().isNull()


def test_navigate_to_attacks_and_back_from_evidence_without_tagging_an_adjacent_frame(make, tmp_path):
    bar = make()
    events = []
    bar.seek.connect(events.append)
    bar.bind(tmp_path, data(tmp_path))
    bar.select(6)
    assert not any(b.isEnabled() for b in bar.buttons.values())
    assert not bar.previous.isEnabled() and not bar.evidence.isEnabled()
    bar.next.click()
    assert events == [7] and not bar.buttons["hit"].isEnabled()
    bar.select(7)
    bar.evidence.click()
    assert events[-1] == 9
    bar.select(9)
    assert ui._text("evidence", frame=7) == bar.observed.text()
    assert not any(b.isEnabled() for b in bar.buttons.values())
    bar.buttons["miss"].click()
    bar.evidence.click()
    bar.next.click()
    assert events == [7, 9, 7, 41]
    bar.select(41)
    assert not bar.next.isEnabled() and not bar.evidence.isEnabled()
    bar.previous.click()
    assert events[-1] == 7
    assert load_verdicts(tmp_path) == {}


def test_manual_labels_never_change_the_measured_result_and_survive_a_reopen(make, tmp_path):
    combat = data(tmp_path)
    before = deepcopy(combat)
    bar = make()
    bar.bind(tmp_path, combat)
    bar.select(7)
    text = bar.observed.text()
    bar.buttons["miss"].click()
    assert bar.buttons["miss"].isChecked() and bar.buttons["clear"].isEnabled()
    assert text == bar.observed.text() and combat == before
    assert load_verdicts(tmp_path) == {7: "miss"}
    bar.select(41)
    assert not any(b.isChecked() for b in bar.buttons.values())
    bar.buttons["unknown"].click()
    assert load_verdicts(tmp_path) == {7: "miss", 41: "unknown"}
    assert bar.status.text() == ui._text("count", n=2, total=2)
    again = make()
    again.bind(tmp_path, combat)
    again.select(7)
    assert again.buttons["miss"].isChecked()
    again.buttons["hit"].click()
    assert again.buttons["hit"].isChecked() and not again.buttons["miss"].isChecked()
    assert load_verdicts(tmp_path) == {7: "hit", 41: "unknown"}
    again.buttons["clear"].click()
    assert not again.buttons["clear"].isEnabled()
    assert load_verdicts(tmp_path) == {41: "unknown"}


def test_rebinding_or_playback_between_press_and_release_never_transplants_a_vote(make, tmp_path):
    bar = make()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    bar.bind(first, data(first))
    bar.select(7)
    bar.buttons["hit"].pressed.emit()
    bar.select(41)
    bar.buttons["hit"].clicked.emit(True)
    assert not load_verdicts(first)
    bar.buttons["miss"].pressed.emit()
    bar.bind(second, data(second))
    bar.select(41)
    bar.buttons["miss"].clicked.emit(True)
    assert not load_verdicts(second) and not load_verdicts(first)
    bar.buttons["miss"].click()
    assert load_verdicts(second) == {41: "miss"} and not load_verdicts(first)
    bar.bind(None, None)
    assert not bar.isVisible()
    assert not any(b.isEnabled() or b.isChecked() for b in bar.buttons.values())


def test_invalid_or_empty_review_is_not_annotatable_and_large_ids_do_not_overflow_qt(make, tmp_path):
    bar = make()
    sample = data(tmp_path)
    sample["attacks"] = []
    bar.bind(tmp_path, sample)
    assert not bar.isVisible()
    sample["summary"].update(sent=0, hp_drop=0, action_only=0)
    bar.bind(tmp_path, sample)
    assert not bar.isVisible()
    large = data(tmp_path)
    large["attacks"][-1]["frame"] = 2**31
    bar.bind(tmp_path, large)
    bar.select(7)
    assert not bar.next.isEnabled()
    bar.select(2**31)
    assert not any(b.isEnabled() for b in bar.buttons.values())
    assert not load_verdicts(tmp_path)


def test_actual_offline_recording_mode_is_required_even_with_an_attack_row(make, tmp_path):
    recording(tmp_path)
    bar = make()
    bar.bind(tmp_path, review_recording(tmp_path))
    bar.select(7)
    assert bar.isVisible() and bar.buttons["hit"].isEnabled()
    bar.select(8)
    assert not any(b.isEnabled() for b in bar.buttons.values())
    file = tmp_path / "trial.json"
    file.write_bytes(file.read_bytes().replace(b'"execute"', b'"read_only"'))
    bar.bind(tmp_path, review_recording(tmp_path))
    bar.select(7)
    assert not bar.isVisible() and not any(b.isEnabled() for b in bar.buttons.values())
    assert not load_verdicts(tmp_path)


def test_failed_write_does_not_show_success_or_overwrite_another_run(make, tmp_path):
    bar = make()
    record = data(tmp_path)
    bar.bind(tmp_path, record)
    bar.select(7)
    bar.buttons["unknown"].click()
    prior = (tmp_path / "attack_verdicts.json").read_bytes()
    (tmp_path / "trial.json").write_bytes(b"{}")
    bar.buttons["hit"].click()
    assert bar.status.text() == ui._text("failed")
    assert bar.buttons["unknown"].isChecked() and not bar.buttons["hit"].isChecked()
    assert not any(b.isEnabled() for b in bar.buttons.values())
    assert (tmp_path / "attack_verdicts.json").read_bytes() == prior
    bar.bind(tmp_path, record)
    bar.select(7)
    assert bar.status.text() == ui._text("unavailable")
    assert not any(b.isEnabled() for b in bar.buttons.values())
