"""Pure layout dashboard widget for live patrol preview and telemetry."""
from __future__ import annotations

from src.gui.qt_compat import Qt, QtGui, QtWidgets
from src.gui.theme import MIN_UI_FONT_PX, make_ui_font

_IGNORED = QtWidgets.QSizePolicy.Policy.Ignored
_PREFERRED = QtWidgets.QSizePolicy.Policy.Preferred
_FIXED = QtWidgets.QSizePolicy.Policy.Fixed


def _make_label(
    name: str,
    pixel_size: int = MIN_UI_FONT_PX,
    *,
    bold: bool = False,
    mono: bool = False,
    word_wrap: bool = False,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
    h_policy: QtWidgets.QSizePolicy.Policy = _IGNORED,
    v_policy: QtWidgets.QSizePolicy.Policy = _FIXED,
) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel()
    lbl.setObjectName(name)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(word_wrap)
    lbl.setAlignment(align)
    lbl.setSizePolicy(h_policy, v_policy)
    font = make_ui_font("Menlo" if mono else "Segoe UI", pixel_size, bold=bold)
    if mono:
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    lbl.setFont(font)
    return lbl


def _make_divider() -> QtWidgets.QFrame:
    line = QtWidgets.QFrame()
    line.setObjectName("patrolDashDivider")
    line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
    line.setFixedHeight(1)
    return line


def _make_bar(name: str) -> QtWidgets.QProgressBar:
    bar = QtWidgets.QProgressBar()
    bar.setObjectName(name)
    bar.setRange(0, 100)
    bar.setValue(0)
    bar.setTextVisible(True)
    bar.setFormat("")
    bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
    bar.setFixedHeight(21)
    bar.setSizePolicy(_IGNORED, _FIXED)
    bar.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX, bold=True))
    return bar


class PatrolDashboard(QtWidgets.QWidget):
    """Compact middle dashboard: 70% preview/history tabs + 30% status card."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PatrolDashboard")
        self.setMinimumSize(920, 330)
        self.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
        self.setStyleSheet(self._stylesheet())
        self._build_ui()

    @staticmethod
    def _stylesheet() -> str:
        px = MIN_UI_FONT_PX
        return (
            f"QTabWidget#patrolDashTabs::pane {{ background-color: #0e131b; border: 1px solid #263242; "
            f"border-radius: 6px; border-top-left-radius: 0px; top: -1px; }}"
            f"QTabWidget#patrolDashTabs QTabBar::tab {{ background-color: #19202b; color: #94a3b8; "
            f"border: 1px solid #263242; border-bottom: none; border-top-left-radius: 5px; "
            f"border-top-right-radius: 5px; padding: 4px 14px; margin-right: 3px; "
            f"font-size: {px}px; min-height: 20px; }}"
            f"QTabWidget#patrolDashTabs QTabBar::tab:selected {{ background-color: #0e131b; "
            f"color: #e6f6ff; border-top: 2px solid #2dd4bf; font-weight: bold; }}"
            f"QTabWidget#patrolDashTabs QTabBar::tab:hover:!selected {{ background-color: #202a38; color: #e2e8f0; }}"
            f"QPushButton#patrolFolderBtn {{ background-color: #1c2430; color: #cbd5e1; "
            f"border: 1px solid #2f4056; border-radius: 4px; padding: 2px 10px; margin: 0px 0px 3px 6px; "
            f"font-size: {px}px; min-height: 20px; }}"
            f"QPushButton#patrolFolderBtn:hover {{ background-color: #243344; border-color: #38bdf8; color: #f1f5f9; }}"
            f"QPushButton#patrolFolderBtn:pressed {{ background-color: #162230; }}"
            f"QPushButton#patrolFolderBtn:disabled {{ color: #64748b; background-color: #151a22; border-color: #232c38; }}"
            f"QLabel#patrolPreview {{ background-color: #090e17; color: #94a3b8; border: none; "
            f"border-radius: 5px; border-top-left-radius: 0px; font-size: 13px; }}"
            f"QPlainTextEdit#patrolHistory {{ background-color: #0b1018; color: #cbd5e1; border: none; "
            f"border-radius: 5px; border-top-left-radius: 0px; padding: 8px 10px; font-size: {px}px; "
            f"selection-background-color: #0e7490; selection-color: #f8fafc; }}"
            f"QFrame#patrolStatusCard {{ background-color: #151a22; border: 1px solid #263242; "
            f"border-top: 2px solid #2dd4bf; border-radius: 6px; }}"
            f"QFrame#patrolDashDivider {{ background-color: #243040; border: none; }}"
            f"QLabel#patrolCaption {{ color: #7dd3fc; font-size: {px}px; font-weight: bold; }}"
            f"QLabel#patrolClock {{ color: #a5f3fc; font-size: 13px; font-weight: bold; }}"
            f"QLabel#patrolDecision {{ color: #67e8f9; font-size: 19px; font-weight: bold; }}"
            f"QLabel#patrolDetail {{ color: #94a3b8; font-size: {px}px; }}"
            f"QLabel#patrolFieldTitle {{ color: #7c8fa6; font-size: {px}px; }}"
            f"QLabel#patrolFeedback {{ color: #e2e8f0; font-size: 13px; font-weight: bold; }}"
            f"QLabel#patrolTarget {{ color: #cbd5e1; font-size: 13px; }}"
            f"QLabel#patrolNote {{ color: #e6c88a; font-size: {px}px; }}"
            f"QProgressBar#patrolHpBar {{ background-color: #211519; color: #f8fafc; "
            f"border: 1px solid #4a232d; border-radius: 4px; text-align: center; font-size: {px}px; font-weight: bold; }}"
            f"QProgressBar#patrolHpBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
            f"stop:0 #991b1b, stop:1 #dc2626); border-radius: 3px; }}"
            f"QProgressBar#patrolMpBar {{ background-color: #101b29; color: #f8fafc; "
            f"border: 1px solid #1e3a5f; border-radius: 4px; text-align: center; font-size: {px}px; font-weight: bold; }}"
            f"QProgressBar#patrolMpBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
            f"stop:0 #0369a1, stop:1 #0284c7); border-radius: 3px; }}"
        )

    def _build_ui(self) -> None:
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 4)
        root.setSpacing(10)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.setObjectName("patrolDashTabs")
        self.tabs.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tabs.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))

        self.preview = _make_label("patrolPreview", 13, align=Qt.AlignmentFlag.AlignCenter, v_policy=_IGNORED)
        self.history = QtWidgets.QPlainTextEdit(self)
        self.history.setObjectName("patrolHistory")
        self.history.setReadOnly(True)
        self.history.setMaximumBlockCount(500)
        self.history.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        history_font = make_ui_font("Menlo", MIN_UI_FONT_PX)
        history_font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        self.history.setFont(history_font)

        self.tabs.addTab(self.preview, "")
        self.tabs.addTab(self.history, "")

        self.folder = QtWidgets.QPushButton(self.tabs)
        self.folder.setObjectName("patrolFolderBtn")
        self.folder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
        self.tabs.setCornerWidget(self.folder, Qt.Corner.TopRightCorner)
        root.addWidget(self.tabs, 7)

        card = QtWidgets.QFrame(self)
        card.setObjectName("patrolStatusCard")
        card.setMinimumWidth(286)
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)

        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.caption = _make_label("patrolCaption", MIN_UI_FONT_PX, bold=True)
        self.clock = _make_label(
            "patrolClock", 13, bold=True, mono=True,
            align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, h_policy=_PREFERRED,
        )
        self.clock.setMinimumWidth(52)
        head.addWidget(self.caption, 1)
        head.addWidget(self.clock, 0)
        layout.addLayout(head)
        self.identity = _make_label("patrolIdentity", 13, bold=True)
        self.identity.setStyleSheet("color: #c3d4ea; font-size: 13px;")
        layout.addWidget(self.identity)
        self.authority_row = QtWidgets.QHBoxLayout()
        self.authority_row.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self.authority_row)

        top_left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        self.decision = _make_label("patrolDecision", 19, bold=True, word_wrap=True, align=top_left, v_policy=_PREFERRED)
        self.decision.setMinimumHeight(50)
        self.decision.setMaximumHeight(66)
        self.detail = _make_label("patrolDetail", MIN_UI_FONT_PX, word_wrap=True, align=top_left, v_policy=_PREFERRED)
        self.detail.setMinimumHeight(18)
        self.detail.setMaximumHeight(38)
        layout.addWidget(self.decision)
        layout.addWidget(self.detail)
        layout.addSpacing(3)
        layout.addWidget(_make_divider())
        layout.addSpacing(3)

        self.feedback_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.feedback = _make_label("patrolFeedback", 13, bold=True)
        self.target_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.target = _make_label("patrolTarget", 13)
        self.recent_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.recent = _make_label("patrolTarget", 13)
        layout.addWidget(self.feedback_title)
        layout.addWidget(self.feedback)
        layout.addSpacing(3)
        layout.addWidget(self.target_title)
        layout.addWidget(self.target)
        layout.addSpacing(3)
        layout.addWidget(self.recent_title)
        layout.addWidget(self.recent)

        layout.addStretch(1)
        layout.addWidget(_make_divider())
        layout.addSpacing(3)

        self.hp = _make_bar("patrolHpBar")
        self.mp = _make_bar("patrolMpBar")
        layout.addWidget(self.hp)
        layout.addSpacing(2)
        layout.addWidget(self.mp)
        layout.addSpacing(3)

        self.note = _make_label("patrolNote", MIN_UI_FONT_PX, word_wrap=True, align=top_left, v_policy=_PREFERRED)
        self.note.setMinimumHeight(34)
        self.note.setMaximumHeight(60)
        layout.addWidget(self.note)

        root.addWidget(card, 3)
