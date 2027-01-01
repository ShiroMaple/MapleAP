"""Local playback. Only explicit human labels can write a separate notes file."""
from __future__ import annotations

from pathlib import Path

from src.core.paths import get_runtime_root
from src.gui.patrol_dashboard import FieldLabel, PatrolPreview
from src.gui.patrol_evidence import LAYERS, LayerMenu, available_layers, describe, label, receipt, view_for
from src.gui.patrol_tasks import run_task
from src.gui.patrol_theme import MAPLE, console_style, tone, window_close_button
from src.gui.patrol_verdict import VerdictBar
from src.gui.qt_compat import QtCore, QtGui, QtWidgets as W, Qt
from src.gui.theme import make_ui_font
from src.replay.review_source import ReviewSource


def _open_run(path):
    from src.telemetry.combat_review import review_recording
    source = ReviewSource(path)
    if not source.clips or source.truncated:
        return source, None
    try:
        return source, review_recording(path)
    except (OSError, ValueError, TypeError, OverflowError):
        return source, None


def _image(raw):
    """Inspect dimensions before decoding even a local user-supplied JPEG."""
    if not raw:
        return None
    buf = QtCore.QBuffer()
    buf.setData(raw)
    buf.open(QtCore.QIODevice.OpenModeFlag.ReadOnly)
    reader = QtGui.QImageReader(buf, b"jpeg")
    size = reader.size()
    if (size.isEmpty() or size.width() * size.height() > 16_000_000
            or max(size.width(), size.height()) > 8192):
        return None
    img = reader.read()
    return None if img.isNull() else QtGui.QPixmap.fromImage(img)


def _choice():
    box = W.QComboBox()
    box.currentTextChanged.connect(box.setToolTip)
    box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(6)
    return box


def _status(text=""):
    item = FieldLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
    item.setMinimumWidth(20)
    return item


def _same_frame(item, row):
    n, at = item["frame"], item.get("time")
    return (row.get("frame", n) == n and
            (at is None or row.get("time") is None or row["time"] == at))


class ReviewDialog(W.QDialog):
    def __init__(self, parent, output=None):
        super().__init__(parent)
        self.setWindowTitle(label("review_title"))
        self.setFont(make_ui_font(pixel_size=13))
        self.resize(984, 680)
        self.setMinimumSize(610, 408)
        self.generation = 0
        self.output = None
        self.source = None
        self.frames = []
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._advance)
        theme = getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setPalette(theme.palette())
        self.setObjectName("patrolReplay")
        self.setStyleSheet(console_style(theme) + f"""
            QDialog#patrolReplay {{ background: {theme.desk}; }}
            QDialog#patrolReplay QToolButton {{
                background: {theme.panel}; color: {theme.text}; border: 1px solid {theme.rim};
                font-size: 13px; padding: 4px 8px; border-radius: {2 if theme.pixel else 6}px; }}
            QDialog#patrolReplay QToolButton:hover, QDialog#patrolReplay QToolButton:checked {{
                background: {theme.tint}; color: {theme.accent}; border-color: {theme.accent}; }}
            QDialog#patrolReplay QToolButton:disabled {{ color: {theme.disabled}; }}
            QDialog#patrolReplay QToolButton#layerOptions {{ padding-right: 15px; }}
        """)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(12, 14, 12, 14)
        root.setSpacing(10)
        row = W.QHBoxLayout()
        # Leave room for the embedded close button on compact displays.
        row.setSpacing(4)
        self.open = W.QPushButton(label("review_open"))
        self.open.clicked.connect(self.browse)
        self.clips, self.events = _choice(), _choice()
        self.clips.currentIndexChanged.connect(self.select_clip)
        self.events.activated.connect(self.jump)
        row.addWidget(self.open)
        row.addWidget(self.clips, 3)
        row.addWidget(self.events, 2)
        self.layers = W.QCheckBox(label("review_layer"))
        self.layers.setChecked(True)
        self.layers.setToolTip(label("review_legend"))
        self.layers.toggled.connect(self._set_layer)
        row.addWidget(self.layers)
        self.screen = PatrolPreview()
        self.screen.idle = False
        self.screen.setWordWrap(True)
        self.screen.setStyleSheet("background: #101922; color: #eaf7ff; border: 0; padding: 0px;")
        self.layer_menu = LayerMenu(self, self.screen)
        self.layer_menu.changed.connect(self._set_layer)
        self.options = W.QToolButton()
        self.options.setObjectName("layerOptions")
        self.options.setMenu(self.layer_menu)
        self.options.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.options.setToolTip(label("layer_menu"))
        self.options.setAccessibleName(label("layer_menu"))
        self.options.setText(f"{len(LAYERS)}/{len(LAYERS)}")
        self.actual = W.QToolButton()
        self.actual.setText("1:1")
        self.actual.setCheckable(True)
        self.actual.setToolTip(label("review_native"))
        self.actual.setAccessibleName(label("review_native"))
        self.actual.toggled.connect(self._scale)
        for button in (self.options, self.actual):
            button.setFont(make_ui_font(pixel_size=13))
            row.addWidget(button)
        self.close_button = window_close_button(self)
        row.addWidget(self.close_button)
        root.addLayout(row)
        self.canvas = W.QScrollArea()
        self.canvas.setFrameShape(W.QFrame.Shape.NoFrame)
        self.canvas.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Ignored)
        self.canvas.setMinimumHeight(66)
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setWidgetResizable(True)
        self.canvas.viewport().setStyleSheet("background: #101922;")
        self.canvas.setWidget(self.screen)
        self.canvas.horizontalScrollBar().valueChanged.connect(lambda _: self.screen.update())
        self.canvas.verticalScrollBar().valueChanged.connect(lambda _: self.screen.update())
        root.addWidget(self.canvas, 1)
        timeline = W.QHBoxLayout()
        self.time = _status()
        self.time.setSizePolicy(W.QSizePolicy.Policy.Fixed, W.QSizePolicy.Policy.Preferred)
        self.time.setFixedWidth(130)
        self.time.setFont(make_ui_font("Consolas", pixel_size=13, bold=True))
        self.scrub = W.QSlider(Qt.Orientation.Horizontal)
        self.scrub.setRange(0, 0)
        self.scrub.valueChanged.connect(self.render)
        self.scrub.sliderPressed.connect(self.pause)
        timeline.addWidget(self.time)
        timeline.addWidget(self.scrub, 1)
        self.previous, self.play, self.next = (W.QPushButton(label("review_"+s)) for s in ("prev", "play", "next"))
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.play.clicked.connect(self.toggle)
        tone(self.play, "primary")
        for b in (self.previous, self.play, self.next):
            b.setAutoDefault(False)
            timeline.addWidget(b)
        self.speed = _choice()
        self.speed.setMinimumContentsLength(3)
        for rate in (.25, .5, 1, 2):
            self.speed.addItem(f"{rate:g}×", rate)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._speed_changed)
        timeline.addWidget(self.speed)
        root.addLayout(timeline)
        details = W.QFrame()
        details.setObjectName("reviewDetails")
        details.setStyleSheet("QFrame#reviewDetails { background: "+theme.panel+
                              "; border: 1px solid "+theme.line+"; border-radius: 8px; }")
        info = W.QGridLayout(details)
        self.plan, self.receipt, self.latency = _status(), _status(), _status()
        for j, (key, field) in enumerate(zip(("decision", "sent", "detail"),
                                             (self.plan, self.receipt, self.latency))):
            title = W.QLabel(label("review_"+key))
            title.setStyleSheet("color: "+theme.muted)
            info.addWidget(title, 0, j)
            field.setFont(make_ui_font(pixel_size=13, bold=True))
            info.addWidget(field, 1, j)
            info.setColumnStretch(j, (4, 3, 5)[j])
        root.addWidget(details)
        self.verdict = VerdictBar(self)
        self.verdict.seek.connect(self.seek)
        root.addWidget(self.verdict)
        self.footer = _status()
        self.footer.setStyleSheet("color: "+theme.muted)
        root.addWidget(self.footer)
        self._reset()
        if output is not None:
            self.load(output)

    def _reset(self):
        self.pause()
        self.frames = []
        self._notes = []
        self._view = None
        self._layer_error = None
        self._first_time = None
        self.clips.clear()
        self.events.clear()
        self.screen.evidence = None
        self.verdict.bind(None, None)
        self.screen.setText(label("review_hint"))
        self._scale()
        self.time.clear()
        for field in (self.plan, self.receipt, self.latency):
            field.setText("—")
            field.setToolTip("")
        for b in (self.events, self.play, self.previous, self.next, self.scrub):
            b.setEnabled(False)
        self.footer.setText("")

    def browse(self):
        self.pause()
        path = W.QFileDialog.getExistingDirectory(self, label("review_open"),
                    str(self.output.parent if self.output else Path(get_runtime_root()) / "build"))
        if path:
            self.load(path)

    def load(self, output):
        self.generation += 1
        self._reset()
        self.source = None
        path = self.output = Path(output)
        self.screen.setText(label("review_loading"))
        run_task(self.generation, lambda: _open_run(path), self._loaded)

    def _loaded(self, generation, value, error):
        if generation != self.generation:
            return
        source, combat = value or (None, None)
        if error or not source or not source.clips:
            self.screen.setText(label("review_empty")+"\n\n"+label("review_hint"))
            self.footer.setText(str(self.output))
            return
        self.source = source
        self._first_time = next((c["start_time"] for c in source.clips
                                 if c.get("kind") == "recording"), None)
        self.verdict.bind(self.output, combat)
        with QtCore.QSignalBlocker(self.clips):
            for chapter in source.clips:
                section = "review_record" if chapter.get("kind") == "recording" else "review_clip"
                triggers = chapter["triggers"]
                title = label("clip_"+triggers[0]["kind"]) if triggers else ""
                desc = f"{label(section)} {chapter.get('part', chapter['id'])}  ·  #{chapter['start_frame']}–{chapter['end_frame']}"
                self.clips.addItem(desc+("  ·  "+title if title else ""), chapter["id"])
        self.select_clip(0)

    def select_clip(self, index, start=0):
        self.pause()
        if index < 0 or self.source is None:
            return
        result = self.source.read_clip(self.clips.itemData(index))
        self.frames = result["frames"]
        self.clips.setToolTip(self.clips.currentText())
        self._gaps = {g["last"]+1: (g["first"], g["last"]) for g in result["gaps"]}
        self.events.clear()
        self.events.addItem(label("review_events"), None)
        for event in result["triggers"]:
            self.events.addItem(f"#{event['frame']}  ·  "+label("clip_"+event["kind"]), event["frame"])
        self.events.setEnabled(bool(result["triggers"]))
        with QtCore.QSignalBlocker(self.scrub):
            self.scrub.setRange(0, max(len(self.frames)-1, 0))
            self.scrub.setValue(max(0, min(start, len(self.frames)-1)))
        if self.frames:
            self.render(self.scrub.value())
        else:
            self._view = self.screen.evidence = None
            self.verdict.select(None)
            self.screen.setText(label("review_empty"))
            self._scale()
            self.previous.setEnabled(False)
            self.next.setEnabled(False)
            self.time.clear()
            for field in (self.plan, self.receipt, self.latency, self.footer):
                field.setText("—")
                field.setToolTip("")
        self.scrub.setEnabled(len(self.frames) > 1)
        self.play.setEnabled(bool(self.frames) and (len(self.frames) > 1 or self._adjacent(1) is not None))

    def _adjacent(self, delta):
        """Only consecutive parts of a recording may play through automatically."""
        if not self.source:
            return None
        current = self.clips.currentIndex()
        other = current+delta
        if current < 0 or not 0 <= other < len(self.source.clips):
            return None
        a, b = self.source.clips[current], self.source.clips[other]
        if a.get("kind") == b.get("kind") == "recording" and b["part"] == a["part"]+delta:
            return b
        return None

    def _change_clip(self, index, start):
        with QtCore.QSignalBlocker(self.clips):
            self.clips.setCurrentIndex(index)
        self.select_clip(index, start)

    def jump(self, index):
        self.pause()
        n = self.events.itemData(index)
        if n is not None and self.frames:
            self.seek(n)

    def seek(self, number):
        """Never equate a neighbouring image with the requested press or proof."""
        self.pause()
        if self.source is None or type(number) is not int:
            return
        for i, item in enumerate(self.frames):
            if item["frame"] == number:
                self.scrub.setValue(i)
                return
        for j, segment in enumerate(self.source.clips):
            if j == self.clips.currentIndex() or not segment["start_frame"] <= number <= segment["end_frame"]:
                continue
            items = self.source.read_clip(segment["id"])["frames"]
            for i, item in enumerate(items):
                if item["frame"] == number:
                    self._change_clip(j, i)
                    return
        self.footer.setText(f"#{number}  ·  "+label("review_frame_absent"))
        self.footer.setToolTip(self.footer.text())

    def _scale(self):
        pix = self.screen._frame
        native = pix is not None and self.actual.isChecked()
        self.actual.setEnabled(pix is not None)
        entering = self.canvas.widgetResizable() and native
        fit = not native
        if self.canvas.widgetResizable() != fit:
            self.canvas.setWidgetResizable(fit)
        if native and self.screen.size() != pix.size():
            self.screen.resize(pix.size())
        if entering:
            # Centre once on the observed player. Keep subsequent user panning.
            overlay = self._view["decision"].get("overlay", {}) if self._view else {}
            x, y = overlay.get("position", (pix.width()/2, pix.height()/2))
            self.canvas.horizontalScrollBar().setValue(round(x-self.canvas.viewport().width()/2))
            self.canvas.verticalScrollBar().setValue(round(y-self.canvas.viewport().height()/2))

    def _set_layer(self):
        chosen = self.screen.evidence_layers
        count = f"{len(chosen)}/{len(LAYERS)}"
        if count != self.options.text():
            self.options.setText(count)
        enabled = self.layers.isChecked()
        self.screen.evidence = self._view if enabled and chosen else None
        self.screen.update()
        if not self.frames:
            return
        note = list(self._notes)
        if enabled and self.screen._frame is not None:
            if not chosen:
                note.append(label("layer_none"))
            elif self._layer_error:
                note.append(label(self._layer_error))
            else:
                visible = chosen & available_layers(self._view)
                if visible:
                    note.append(" · ".join(label("layer_"+k) for k in LAYERS if k in visible))
                else:
                    note.append(label("layer_no_data"))
        if not note and self.output:
            note.append(self.output.name)
        self.footer.setText("    /    ".join(note))
        self.footer.setToolTip(self.footer.text())

    def _frame_notes(self, index):
        item = self.frames[index]
        n = item["frame"]
        note = []
        if not _same_frame(item, item["decision"]) or not _same_frame(item, item["execution"]):
            note.append(label("layer_bad_frame"))
        if self.source.truncated:
            note.append(label("review_partial"))
        if n in self._gaps:
            first, last = self._gaps[n]
            span = f"#{first}" if first == last else f"#{first}–{last}"
            note.append(label("review_gap")+" "+span)
        missing = [label("missing_"+key) for key in item.get("missing", ())]
        if missing:
            note.append(label("review_unknown")+" · "+", ".join(missing))
        if self.screen._frame is None and item.get("image"):
            note.append(label("review_unreadable"))
        prior = self.frames[index-1] if index else self._adjacent(-1)
        if prior:
            a = prior.get("time") if index else prior.get("end_time")
            b = item.get("time")
            if a is None or b is None or b <= a:
                note.append(label("review_no_timing"))
            elif (b-a)/self.speed.currentData() > 1.5:
                note.append(f"{label('review_shortened')}  ·  {b-a:.2f}s")
        return note

    def render(self, index):
        if not self.frames or not 0 <= index < len(self.frames):
            return
        if self.scrub.value() != index:
            with QtCore.QSignalBlocker(self.scrub):
                self.scrub.setValue(index)
        item = self.frames[index]
        decision = item["decision"] if _same_frame(item, item["decision"]) else {}
        result = item["execution"] if _same_frame(item, item["execution"]) else {}
        pixmap = _image(self.source.read_image_bytes(item))
        self._view = self._layer_error = self.screen.evidence = None
        if pixmap is None:
            key = "review_unreadable" if item.get("image") else "review_missing"
            if self._unsampled(item):
                key = "review_unsampled"
            self.screen.setText(label(key))
        else:
            self.screen.set_frame(pixmap)
            size = [pixmap.width(), pixmap.height()]
            if item.get("size") and list(item["size"]) != size:
                self._layer_error = "layer_bad_size"
            elif decision:
                self._view = view_for(dict(item, size=size))
        self._scale()
        self._notes = self._frame_notes(index)
        self._set_layer()
        self.previous.setEnabled(index > 0 or self._adjacent(-1) is not None)
        self.next.setEnabled(index+1 < len(self.frames) or self._adjacent(1) is not None)
        n = item["frame"]
        self.verdict.select(n)
        recording = self.source.clips[self.clips.currentIndex()].get("kind") == "recording"
        begin = self._first_time if recording else self.frames[0].get("time")
        now = item.get("time")
        stamp = f"+{now-begin:.2f}s" if begin is not None and now is not None and now >= begin else "—"
        self.time.setText(f"#{n}  {stamp}")
        timing = decision.get("timing", {})
        age = decision.get("decision_ms", timing.get("decision_age_ms"))
        hp, mp = decision.get("hp"), decision.get("mp")
        parts = ([f"{age:.1f} ms"] if age is not None else [])
        parts.extend(f"{k} {v:g}%" for k, v in (("HP", hp), ("MP", mp)) if v is not None)
        why = item.get("stop", {}).get("reason")
        sent = result.get("sent")
        message = receipt(sent)
        if why:
            ended = label("review_stopped") + " · " + receipt(why)
            message = ended + ("  /  " + message if sent and sent != why else "")
        for field, text in ((self.plan, describe(decision) if decision else label("review_unknown")),
                            (self.receipt, message),
                            (self.latency, "  ·  ".join(parts) or "—")):
            field.setText(text)
            field.setToolTip(text)
        self.plan.setToolTip(str(decision.get("reason") or self.plan.text()))
        if sent and not why:
            self.receipt.setToolTip(sent)

    def _move(self, delta):
        i = self.scrub.value() + delta
        if 0 <= i < len(self.frames):
            self.scrub.setValue(i)
        elif (other := self._adjacent(delta)) is not None:
            self._change_clip(self.clips.currentIndex()+delta, 0 if delta > 0 else other["count"]-1)

    def step(self, delta):
        self.pause()
        self._move(delta)

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.frames:
            if self.scrub.value() == len(self.frames)-1 and not self._adjacent(1):
                self.scrub.setValue(0)
            self._schedule()

    def _speed_changed(self):
        if self.frames:
            self._notes = self._frame_notes(self.scrub.value())
            self._set_layer()
        if self.timer.isActive():
            self._schedule()

    def _unsampled(self, item):
        return (not item.get("image") and item["frame"] in self.source.unsampled
                and self.source.clips[self.clips.currentIndex()].get("kind") == "recording")

    def _play_delta(self):
        # Only automatic playback may skip deliberately unsampled decisions.
        # A step, seek or event jump always shows that exact frame, even if blank.
        now = self.scrub.value()
        index = now + 1
        while index < len(self.frames)-1 and self._unsampled(self.frames[index]):
            index += 1
        return index - now

    def _schedule(self):
        i = self.scrub.value()
        if not self.frames:
            self.pause()
            return
        if i+1 < len(self.frames):
            b = self.frames[i+self._play_delta()].get("time")
        elif (other := self._adjacent(1)) is not None:
            b = other["start_time"]
        else:
            self.pause()
            return
        a = self.frames[i].get("time")
        seconds = b-a if a is not None and b is not None and b > a else .12
        self.play.setText(label("review_pause"))
        self.timer.start(round(min(1500, max(16, seconds*1000/self.speed.currentData()))))

    def _advance(self):
        if self.frames:
            self._move(self._play_delta())
            self._schedule()

    def pause(self):
        self.timer.stop()
        self.play.setText(label("review_play"))

    def done(self, result):
        self.generation += 1
        self.pause()
        super().done(result)
