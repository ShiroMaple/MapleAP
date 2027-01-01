"""Human annotations for exact, observed attack frames in a local review."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from pathlib import Path

from src.core.i18n import i18n
from src.gui.patrol_dashboard import FieldLabel
from src.gui.patrol_theme import MAPLE
from src.gui.qt_compat import Qt, QtWidgets as W, Signal
from src.gui.theme import make_ui_font
from src.replay.verdicts import VerdictBook, VerdictError
from src.telemetry.combat_review import clean_combat_review

_TEXT = {
    "observed": ("自动观测", "自動觀測", "Observed"),
    "human": ("人工判定", "人工判定", "Your label"),
    "hit": ("命中", "命中", "Hit"),
    "miss": ("空放", "空放", "Miss"),
    "unknown": ("未知", "未知", "Unknown"),
    "clear": ("清除", "清除", "Clear"),
    "prev": ("上一击", "上一擊", "Prev attack"),
    "next": ("下一击", "下一擊", "Next attack"),
    "follow": ("证据帧", "證據幀", "Evidence"),
    "return": ("返回攻击帧", "返回攻擊幀", "Back to attack"),
    "absent": ("当前帧没有攻击回执", "目前畫面沒有攻擊回報", "No attack recorded on this frame"),
    "evidence": ("第 {frame} 帧攻击的后续画面", "第 {frame} 幀攻擊的後續畫面", "Follow-up to attack #{frame}"),
    "hp_drop": ("目标血条下降", "目標血條下降", "Target HP bar fell"),
    "action_only": ("仅确认发出攻击", "僅確認發出攻擊", "Attack sent"),
    "occluded": ("目标暂不可见", "目標暫不可見", "Target out of sight"),
    "ambiguous": ("证据不足", "證據不足", "Inconclusive"),
    "pending": ("等待后续画面", "等待後續畫面", "Awaiting follow-up"),
    "note": ("血条变化无法单独证明这一击命中。人工判定只保存在本轮目录，不会修改自动观测。",
             "血條變化無法單獨證明這一擊命中。人工判定僅存於本輪資料夾，不會修改自動觀測。",
             "A change in the bar alone cannot confirm a hit. Your labels stay in this recording, separately from observations."),
    "count": ("已标 {n} / {total}", "已標 {n} / {total}", "{n} / {total} labelled"),
    "recent": ("仅列最近 {count} 击，较早 {omitted} 击未列出。", "僅列最近 {count} 擊，較早 {omitted} 擊未列出。",
               "Showing the last {count} attacks. {omitted} earlier attacks are omitted."),
    "unavailable": ("无法核对标注，已禁用保存", "無法核對標記，已停用儲存", "Cannot verify labels. Saving disabled."),
    "failed": ("保存失败，请重新打开录像", "儲存失敗，請重新開啟錄影", "Save failed. Reopen this recording."),
}


def _text(key, **kwargs):
    index = {"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)
    return _TEXT[key][index].format(**kwargs)


def _button(key, callback):
    button = W.QPushButton(_text(key))
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


def _theme(parent):
    while parent is not None:
        appearance = getattr(parent, "appearance", None)
        if getattr(appearance, "theme", None) is not None:
            return appearance.theme
        parent = parent.parentWidget()
    return MAPLE


def _field():
    field = FieldLabel()
    field.setTextFormat(Qt.TextFormat.PlainText)
    field.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
    field.setMinimumWidth(40)
    return field


def _navigable(frame):
    # Signal(int) must never wrap a large journal ID into another frame.
    return type(frame) is int and 0 < frame <= 2**31-1


class VerdictBar(W.QFrame):
    """Display machine evidence and human verdicts independently. No implicit selection."""

    seek = Signal(int)

    def __init__(self, parent):
        super().__init__(parent)
        theme = _theme(parent)
        self.setObjectName("verdictBar")
        self.setFont(make_ui_font())
        self.setPalette(theme.palette())
        self.setStyleSheet(_style(theme))
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(10, 7, 10, 7)
        body.setSpacing(5)
        first, second = W.QHBoxLayout(), W.QHBoxLayout()
        for line, key in ((first, "observed"), (second, "human")):
            line.setSpacing(6)
            title = W.QLabel(_text(key))
            title.setObjectName("title")
            title.setToolTip(_text("note"))
            line.addWidget(title)
            body.addLayout(line)
        self.observed = _field()
        first.addWidget(self.observed, 1)
        self.previous = _button("prev", lambda: self._jump(self._prev))
        self.next = _button("next", lambda: self._jump(self._next))
        self.evidence = _button("follow", lambda: self._jump(self._proof))
        for button in (self.previous, self.next, self.evidence):
            first.addWidget(button)
        self.buttons = {}
        for name in ("hit", "miss", "unknown", "clear"):
            button = _button(name, lambda _checked=False, key=name: self._save(key))
            button.setCheckable(name != "clear")
            button.pressed.connect(self._arm)
            button.setToolTip(_text("note"))
            second.addWidget(button)
            self.buttons[name] = button
        self.status = _field()
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        second.addWidget(self.status, 1)
        self.bind(None, None)

    def bind(self, output: Path | None, combat: dict | None):
        """Reset all state before changing directory, including any in-flight click."""
        self._armed = self._book = self._frame = None
        self._values = {}
        self._shots = {}
        self._after = {}
        self._error = ""
        data = clean_combat_review(combat)
        if data and output is not None:
            for shot in data["attacks"]:
                frame = shot["frame"]
                if not _navigable(frame):
                    continue
                self._shots[frame] = shot
                proof = shot.get("evidence_frame")
                if _navigable(proof) and proof > frame:
                    self._after[proof] = frame
        self._ids = tuple(self._shots)
        self._extra = data["summary"]["omitted"] if data else 0
        if self._ids:
            try:
                self._book = VerdictBook(output, data)
                self._values = self._book.values
            except VerdictError:
                self._error = _text("unavailable")
        self._progress()
        self.select(None)
        self.setVisible(bool(self._ids))

    def _progress(self):
        tagged = sum(i in self._values for i in self._ids)
        status = self._error or _text("count", n=tagged, total=len(self._ids))
        help_text = _text("note")
        if self._extra:
            help_text = _text("recent", count=len(self._ids), omitted=self._extra) + "\n" + help_text
        self.status.setText(status)
        self.status.setToolTip(status + "\n" + help_text)
        self.status.setProperty("failure", bool(self._error))
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _jump(self, frame):
        if _navigable(frame):
            self.seek.emit(frame)

    def select(self, frame: int | None):
        """Only the exact attack frame may be tagged, never a nearby image."""
        current = frame if _navigable(frame) else None
        if current != self._frame:
            self._armed = None
        self._frame = current
        shot = self._shots.get(current)
        left = bisect_left(self._ids, current or 0)
        right = bisect_right(self._ids, current or 0)
        self._prev = self._ids[left-1] if left else None
        self._next = self._ids[right] if right < len(self._ids) else None
        self.previous.setEnabled(self._prev is not None)
        self.next.setEnabled(self._next is not None)
        self._proof = None
        key = "follow"
        if shot:
            text = f"#{current}  ·  " + _text(shot["status"])
            if shot["status"] == "hp_drop":
                text += f"  {shot['hp_before']:.1%} → {shot['hp_after']:.1%}"
            proof = shot.get("evidence_frame")
            if _navigable(proof) and proof > current:
                self._proof = proof
        elif current in self._after:
            self._proof = self._after[current]
            key = "return"
            text = _text("evidence", frame=self._proof)
        else:
            text = _text("absent")
        self.observed.setText(text)
        self.observed.setToolTip(text + "\n" + _text("note"))
        self.evidence.setEnabled(self._proof is not None)
        self.evidence.setText(_text(key) + (f" #{self._proof}" if self._proof else ""))
        value = self._values.get(current) if shot else None
        for name, button in self.buttons.items():
            button.setChecked(value == name)
            button.setEnabled(bool(shot and self._book and (name != "clear" or value is not None)))

    def _arm(self):
        self._armed = self._frame

    def _save(self, key):
        frame, armed = self._frame, self._armed
        self._armed = None
        if frame in self._shots and frame == armed and self._book:
            try:
                self._book.set(frame, None if key == "clear" else key)
                self._values = self._book.values
            except VerdictError:
                self._error = _text("failed")
                self._book = None
            self._progress()
        self.select(frame)


def _style(t):
    radius = 2 if t.pixel else 7
    return f"""
        QFrame#verdictBar {{ background: {t.panel}; border: 1px solid {t.line}; border-radius: {radius}px; }}
        QFrame#verdictBar QLabel {{ background: transparent; color: {t.text}; font-size: 13px; border: 0; }}
        QFrame#verdictBar QLabel#title {{ color: {t.muted}; font-size: 12px; font-weight: 600; }}
        QFrame#verdictBar QLabel[failure="true"] {{ color: {t.danger}; }}
        QFrame#verdictBar QPushButton {{ color: {t.text}; background: {t.low}; border: 1px solid {t.rim};
            border-radius: {radius}px; padding: 4px 9px; font-size: 12px; }}
        QFrame#verdictBar QPushButton:hover {{ color: {t.accent}; background: {t.tint}; border-color: {t.accent}; }}
        QFrame#verdictBar QPushButton:checked {{ color: {t.on_solid}; background: {t.solid}; border-color: {t.solid}; }}
        QFrame#verdictBar QPushButton:disabled {{ color: {t.disabled}; background: {t.low}; border-color: {t.line}; }}
    """
