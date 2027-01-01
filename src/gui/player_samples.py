"""Guided, local-only enrollment from the idle preview or original PNGs."""
from __future__ import annotations

from datetime import datetime
from time import monotonic

import cv2

from src.core.i18n import tr
from src.core.image_io import read_image
from src.core.player_samples import POSES, available_portraits, history, local_id, read_portrait
from src.decision.loadout import describe
from src.gui.patrol_theme import symbol
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W
from src.gui.theme import make_ui_font
from src.vision.player_samples import SampleError, SampleSet


def label(key, **args):
    return tr("patrol_ui.sample_" + key, **args)


def _image(pixels):
    h, w = pixels.shape[:2]
    fmt = QtGui.QImage.Format
    img = QtGui.QImage(pixels.data, w, h, pixels.strides[0],
                       fmt.Format_BGR888 if pixels.ndim == 3 else fmt.Format_Grayscale8)
    return QtGui.QPixmap.fromImage(img.copy())


def _direction(side, color):
    """Small direction cues for empty cards, independent of game artwork."""
    pix = QtGui.QPixmap(112, 112)
    pix.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    pen = QtGui.QPen(QtGui.QColor(color), 2.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    if side == "back":
        p.drawLine(28, 3, 28, 12)
        p.drawLine(28, 40, 28, 53)
        p.drawEllipse(21, 13, 14, 14)
        p.drawArc(15, 30, 26, 20, 0, 180 * 16)
    else:
        if side == "right":
            p.translate(56, 0)
            p.scale(-1, 1)
        p.drawEllipse(25, 13, 14, 14)
        p.drawArc(19, 30, 26, 20, 0, 180 * 16)
        p.drawLine(6, 20, 18, 20)
        p.drawLine(6, 20, 11, 15)
        p.drawLine(6, 20, 11, 25)
    p.end()
    pix.setDevicePixelRatio(2)
    return pix


class PlayerSampleDialog(W.QDialog):
    """The dialog owns a draft only. Cancel never changes the active revision."""

    def __init__(self, parent, profile, characters, current_frame, theme, *, character=None):
        super().__init__(parent)
        self.samples = SampleSet(profile, characters)
        self.current_frame = current_frame
        self.start_capture = None
        self._poll = QtCore.QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._read_pending)
        self.finished.connect(lambda _: self._poll.stop())
        self.theme = t = theme
        self.saved = None
        self.cards, self.capture = {}, {}
        self.setWindowTitle(label("player"))
        self.setWindowIcon(symbol("camera", t.accent))
        self.setObjectName("sampleDialog")
        self.setPalette(t.palette())
        self.setFont(make_ui_font())
        r = 2 if t.pixel else 10
        self.setStyleSheet(f"""
            QDialog#sampleDialog {{ background:{t.desk}; }}
            QDialog#sampleDialog QLabel, QDialog#sampleDialog QCheckBox {{
                background: transparent; color:{t.text}; border:0; font-size:13px; }}
            QDialog#sampleDialog QFrame#card {{
                background:{t.panel}; border:1px solid {t.line}; border-radius:{r}px; }}
            QDialog#sampleDialog QLabel#field {{
                background:{t.low}; border-radius:{r}px; color:{t.muted}; }}
            QDialog#sampleDialog QLabel#headline {{ font-size:21px; font-weight:700; }}
            QDialog#sampleDialog QLabel#name {{ font-size:16px; font-weight:700; }}
            QDialog#sampleDialog QLabel#caption {{ color:{t.muted}; }}
            QDialog#sampleDialog QLabel#progress {{ color:{t.accent}; font-weight:700; }}
            QDialog#sampleDialog QLabel#message {{ color:{t.accent}; font-size:12px; }}
            QDialog#sampleDialog QLabel#message[error="true"] {{ color:{t.danger}; }}
            QDialog#sampleDialog QPushButton {{ color:{t.accent}; background:{t.panel};
                border:1px solid {t.rim}; border-radius:{r//2}px; padding:6px 10px; font-size:13px; }}
            QDialog#sampleDialog QPushButton:hover {{ border-color:{t.accent}; background:{t.tint}; }}
            QDialog#sampleDialog QPushButton#primary {{ color:{t.on_solid}; background:{t.solid};
                font-weight:700; border:1px solid {t.solid}; padding:8px 16px; }}
            QDialog#sampleDialog QPushButton:disabled, QDialog#sampleDialog QPushButton#primary:disabled {{
                color:{t.disabled}; background:{t.low}; border-color:{t.line}; }}
        """)
        main = W.QVBoxLayout(self)
        main.setContentsMargins(22, 18, 22, 18)
        main.setSpacing(11)
        heading = W.QHBoxLayout()
        heading.addWidget(self._text(label("player"), "headline"))
        heading.addStretch()
        self.albums = W.QComboBox()
        self.albums.hide()
        if self.samples.classic:
            self.albums.setToolTip(label("cn_albums"))
            self.albums.setMaximumWidth(210)
            self.albums.addItem(label("cn_new"))
            jobs = profile["vision"]["player_identity"]["job_labels"]
            try:
                for record in available_portraits(profile, jobs, skip_invalid=True):
                    album = record.album
                    self.albums.addItem(f"{album.name} · {jobs[album.job]}", album.character)
            except (OSError, ValueError):
                self.albums.setToolTip(label("invalid"))
            self.albums.activated.connect(self._switch_album)
            self.albums.setVisible(self.albums.count() > 1)
            heading.addWidget(self.albums)
        self.history = W.QComboBox()
        self.history.setToolTip(label("history"))
        self.history.hide()
        self.history.activated.connect(self._restore)
        heading.addWidget(self.history)
        self.progress = self._text("", "progress")
        heading.addWidget(self.progress)
        main.addLayout(heading)
        guide = "cn_guide" if self.samples.classic else "guide"
        main.addWidget(self._text(label(guide), "caption", wrap=True))

        row = W.QHBoxLayout(self._card(main))
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(14)
        self.portrait = self._text("", "field")
        self.portrait.setFixedSize(72, 72)
        self.portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.portrait.setPixmap(symbol("target", t.accent).pixmap(28, 28))
        row.addWidget(self.portrait)
        info = W.QVBoxLayout()
        self.name = self._text(label("waiting"), "name")
        self.keys = self._text(label("source"), "caption", wrap=True)
        info.addWidget(self.name)
        info.addWidget(self.keys)
        row.addLayout(info, 1)
        identity = W.QVBoxLayout()
        self.use_frame = self._button(label("read"), lambda: self.take(None))
        identity.addWidget(self.use_frame)
        identity.addWidget(self._button(label("import"), lambda: self.pick(None)))
        row.addLayout(identity)

        columns = W.QHBoxLayout()
        columns.setSpacing(10)
        for i, side in enumerate(POSES, 1):
            col = W.QVBoxLayout(self._card(columns))
            col.setContentsMargins(12, 12, 12, 12)
            col.setSpacing(9)
            title = "cn_back" if self.samples.classic and side == "back" else side
            col.addWidget(self._text(f"0{i}   {label(title)}", "progress"))
            area = self._text("", "field")
            area.setFixedHeight(124)
            area.setAlignment(Qt.AlignmentFlag.AlignCenter)
            area.setPixmap(_direction(side, t.accent))
            self.cards[side] = area
            col.addWidget(area)
            commands = W.QHBoxLayout()
            commands.setSpacing(6)
            button = self._button(label("capture"), lambda checked=False, key=side: self.take(key))
            self.capture[side] = button
            commands.addWidget(button, 1)
            commands.addWidget(self._button(label("import"), lambda checked=False, key=side: self.pick(key)))
            col.addLayout(commands)
        main.addLayout(columns)
        self.message = self._text("", "message", wrap=True)
        self.message.setMinimumHeight(34)
        main.addWidget(self.message)
        self.confirm = W.QCheckBox(label("confirm_identity" if self.samples.classic else "confirm"))
        self.confirm.toggled.connect(self.refresh)
        main.addWidget(self.confirm)
        footer = W.QHBoxLayout()
        self.privacy = self._text(label("privacy"), "caption", wrap=True)
        footer.addWidget(self.privacy, 1)
        footer.addWidget(self._button(label("cancel"), self.reject))
        self.commit = self._button("", self.store)
        self.commit.setObjectName("primary")
        footer.addWidget(self.commit)
        main.addLayout(footer)
        self.resize(732, 540)
        self.refresh()
        image = self.current_frame()
        if image is not None:
            self.take(None, image)
        elif local_id(character) and (not self.samples.classic or self.albums.findData(character) > 0):
            self._load_current(character)

    def _switch_album(self, index):
        self._poll.stop()
        # Browsing is local only. Never promote a saved name to a live identity.
        self.samples = SampleSet(self.samples.profile, {})
        self.history.clear()
        self.history.hide()
        self.confirm.setChecked(False)
        self.name.setText(label("waiting"))
        self.keys.setText(label("source"))
        self.portrait.setPixmap(symbol("target", self.theme.accent).pixmap(28, 28))
        for side in POSES:
            self.cards[side].setPixmap(_direction(side, self.theme.accent))
            self.capture[side].setText(label("capture"))
        self.refresh()
        if index > 0:
            self._load_current(self.albums.itemData(index))

    def _load_current(self, character):
        try:
            saved = read_portrait(self.samples.profile["profile_name"], character)
            if saved.complete:
                self._set_history(saved)
            if saved.complete or self.samples.classic:
                self.samples.restore(saved)
                self._display()
        except (OSError, ValueError, KeyError, cv2.error):
            self._message(label("invalid"), True)

    def _set_history(self, saved):
        self.history.clear()
        for item in history(saved.album):
            timestamp = datetime.fromtimestamp(item.directory.stat().st_mtime)
            title = label("current") if item == saved else label("history")
            self.history.addItem(f"{title}   {timestamp:%Y-%m-%d %H:%M:%S}", item)
            if item == saved:
                self.history.setCurrentIndex(self.history.count() - 1)
        self.history.setVisible(self.history.count() > 1)

    def _restore(self, index):
        self._poll.stop()
        record = self.history.itemData(index)
        if record is None:
            return
        try:
            self.samples.restore(record)
            self._display()
        except (OSError, ValueError, KeyError, cv2.error):
            self._message(label("invalid"), True)

    @staticmethod
    def _card(layout):
        frame = W.QFrame()
        frame.setObjectName("card")
        layout.addWidget(frame, 1 if isinstance(layout, W.QHBoxLayout) else 0)
        return frame

    @staticmethod
    def _text(text, role, *, wrap=False):
        widget = W.QLabel(text)
        widget.setTextFormat(Qt.TextFormat.PlainText)
        widget.setObjectName(role)
        widget.setWordWrap(wrap)
        return widget

    @staticmethod
    def _button(text, action):
        button = W.QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(action)
        return button

    def _message(self, text, error=False):
        if error:
            self.confirm.setChecked(False)
        self.message.setProperty("error", error)
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)
        self.message.setText(text)

    def refresh(self):
        count = len(self.samples.poses)
        self.progress.setText(label("progress", count=count))
        self.commit.setText(label("save" if count else "save_plate"))
        self.commit.setEnabled(bool(self.samples.identity and count in (0, len(POSES)) and self.confirm.isChecked()))
        if not self.samples.identity:
            self._message(label("first"))
        elif count == len(POSES):
            self._message(label("ready"))
        elif count:
            self._message(label("incomplete"))
        elif self.samples.classic:
            self._message(label("cn_plate"))
        else:
            self._message(label("name_only"))

    def pick(self, side):
        self._poll.stop()
        path, _ = W.QFileDialog.getOpenFileName(self, label("import"), "", "PNG (*.png)")
        if path:
            try:
                frame = read_image(path)
            except (cv2.error, OSError):
                frame = None
            if frame is None:
                self._message(label("size"), True)
                return
            self.take(side, frame)

    def _read_pending(self):
        frame = self.current_frame()
        if frame is not None:
            self.take(self._side, frame)
        elif monotonic() >= self._deadline:
            self._poll.stop()
            self._message(label("no_frame"), True)

    def take(self, side, frame=None):
        self._poll.stop()
        if frame is None:
            frame = self.current_frame()
        if frame is None:
            if self.start_capture and self.start_capture():
                self._side, self._deadline = side, monotonic() + 5.
                self._message(label("loading"))
                self._poll.start()
            else:
                self._message(label("no_frame"), True)
            return
        try:
            first = self.samples.identity is None
            shot = self.samples.take(frame, side)
            if first and (shot.album.directory / "current").is_file():
                active = read_portrait(shot.album.profile, shot.album.character)
                if active.complete:
                    self._set_history(active)
                    if not side:
                        self.samples.restore(active)
            if self.samples.classic and side:
                # A fresh photo is a draft. Do not allow browsing to discard it.
                self.albums.setEnabled(False)
                self.history.setEnabled(False)
            self._display()
        except SampleError as exc:
            self._message(tr("patrol_ui." + str(exc)), True)
        except (ValueError, OSError, KeyError, cv2.error):
            self._message(label("invalid"), True)

    def _display(self):
        shot = self.samples.identity
        preset = self.samples.characters[shot.album.job]
        if self.samples.classic:
            self.albums.setCurrentIndex(max(0, self.albums.findData(shot.album.character)))
            self.keys.setText(label("no_input"))
        else:
            try:
                avatar = describe(self.samples.profile, shot.album.job, preset)["loadout"]["character"]
                keys = avatar["keybindings"]
                self.keys.setText(label("keys", **{k: str(v).upper() for k, v in keys.items()}))
            except (KeyError, ValueError, OSError):
                # A missing preset must not prevent the user saving identity samples.
                self.keys.setText(label("actions_pending"))
        self.confirm.setText(label("confirm_identity" if self.samples.classic else "confirm"))
        self.name.setText(f"{shot.album.name}   ·   {shot.label}")
        cover = self.samples.poses.get("left", shot)
        self.portrait.setPixmap(_image(cover.avatar).scaled(self.portrait.size(), Qt.AspectRatioMode.KeepAspectRatio))
        for side, captured in self.samples.poses.items():
            self.cards[side].setPixmap(_image(captured.avatar))
            self.capture[side].setText(label("retake"))
        self.confirm.setChecked(False)
        self.refresh()

    def store(self):
        self._poll.stop()
        if not self.commit.isEnabled():
            return
        try:
            self.saved = self.samples.save()
        except SampleError as exc:
            self._message(tr("patrol_ui." + str(exc)), True)
            return
        except (OSError, ValueError, cv2.error):
            self._message(label("save_error"), True)
            return
        self.accept()
