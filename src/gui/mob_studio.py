"""Read-only collection and human review of local monster screenshots."""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from src.core.config import config
from src.core.context import context
from src.core.i18n import tr
from src.core.paths import resolve_writable_path
from src.engine import engine
from src.gui.qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt, Signal
from src.gui.theme import make_ui_font
from src.vision.mob_samples import ReviewSession, Sampler, SPLITS, reuse_boxes
from src.vision.mob_templates import TemplateProbe, pose_directory


def label(key, **values):
    return tr("mob_studio." + key, **values)


class BoxCanvas(W.QWidget):
    selected = Signal(int)
    edited = Signal()
    removed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 300)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.image = G.QImage()
        self.objects = []
        self.index = -1
        self.drag = None
        self.species = ""
        self.names = {}

    def load(self, image, objects):
        self.image = G.QImage()
        if image is not None:
            h, w = image.shape[:2]
            self.image = G.QImage(image.data, w, h, image.strides[0], G.QImage.Format.Format_BGR888).copy()
        self.objects, self.drag = deepcopy(objects), None
        self.select(-1)

    def select(self, index):
        self.index = index
        self.selected.emit(index)
        self.update()

    def target(self):
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return C.QRectF((self.width()-size.width()) / 2, (self.height()-size.height()) / 2,
                        size.width(), size.height())

    def to_image(self, point):
        rect = self.target()
        return tuple(max(0, min(limit, round((value-origin) * limit / span)))
                     for value, origin, span, limit in (
                         (point.x(), rect.x(), rect.width(), self.image.width()),
                         (point.y(), rect.y(), rect.height(), self.image.height())))

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#10161d"))
        p.setFont(make_ui_font(pixel_size=13, bold=True))
        if self.image.isNull():
            p.setPen(G.QColor("#cad5e4"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, label("welcome"))
            return
        rect = self.target()
        p.drawImage(rect, self.image)
        sx, sy = rect.width()/self.image.width(), rect.height()/self.image.height()
        p.translate(rect.topLeft())
        for i, obj in enumerate(self.objects):
            x, y, r, b = obj["box"]
            color = G.QColor("#ffda4b" if i == self.index else "#ff9296" if obj["occluded"] else "#55f4db")
            p.setPen(G.QPen(color, 2))
            box = C.QRectF(x*sx, y*sy, (r-x)*sx, (b-y)*sy)
            p.drawRect(box)
            if i == self.index:
                for point in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                    p.fillRect(C.QRectF(point.x()-3, point.y()-3, 6, 6), color)
            title = self.names.get(obj["species"], obj["species"]) + (" *" if obj["occluded"] else "")
            width = p.fontMetrics().horizontalAdvance(title) + 8
            tag = C.QRectF(min(x*sx, rect.width()-width), max(0, y*sy-19), width, 18)
            p.fillRect(tag, G.QColor("#10161d"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, title)

    def mousePressEvent(self, event):
        if self.image.isNull() or not self.target().contains(event.position()):
            return
        x, y = self.to_image(event.position())
        pad = 6 * self.image.width() / self.target().width()
        if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            for i in reversed(range(len(self.objects))):
                a, b, c, d = self.objects[i]["box"]
                corner = min(abs(x-a), abs(x-c)) <= pad and min(abs(y-b), abs(y-d)) <= pad
                if not corner and not (a <= x <= c and b <= y <= d):
                    continue
                self.select(i)
                if event.button() == Qt.MouseButton.RightButton:
                    self.removed.emit()
                elif corner:
                    self.drag = ("resize", c if abs(x-a) < abs(x-c) else a,
                                 d if abs(y-b) < abs(y-d) else b, [a, b, c, d])
                else:
                    self.drag = ("move", x, y, [a, b, c, d])
                return
        self.select(-1)
        if event.button() == Qt.MouseButton.LeftButton and self.species:
            self.drag = ("add", x, y, None)

    def mouseMoveEvent(self, event):
        if not self.drag:
            return
        mode, x, y, original = self.drag
        u, v = self.to_image(event.position())
        if mode == "move":
            a, b, c, d = original
            dx = max(-a, min(u-x, self.image.width()-c))
            dy = max(-b, min(v-y, self.image.height()-d))
            box = [a+dx, b+dy, c+dx, d+dy]
        else:
            if abs(u-x) < 2 or abs(v-y) < 2:
                return
            box = [min(x, u), min(y, v), max(x, u), max(y, v)]
        if mode == "add":
            self.objects.append(dict(species=self.species, box=box, occluded=False))
            self.drag = ("resize", x, y, None)
            self.select(len(self.objects)-1)
        self.objects[self.index]["box"] = box
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag:
            mode, _, _, original = self.drag
            self.drag = None
            if mode != "add" and self.objects[self.index]["box"] != original:
                self.edited.emit()


class MobStudio(W.QDialog):
    """Collect one short burst, then review. Workers never interact with the engine."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFont(make_ui_font())
        self.setWindowTitle(label("title"))
        self.resize(1220, 790)
        self.profile = config.get("active_profile") or ""
        self.size_px = config.get("vision.detection.mob_appearance.frame_size")
        self.settings = config.get("vision.detection.sample_studio", {})
        self.templates = config.get("vision.detection.template_benchmark", {})
        self.root = Path(resolve_writable_path("captures/mobs")).resolve() / self.profile
        directory = self.settings.get("directory")
        self.path = pose_directory(directory) if directory else None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.timer = C.QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self.tick)
        self.session = self.pending = None
        self.owned = self.live = False
        self.skipped = 0
        self.index = -1
        self.history = []
        self.setup()
        self.controls()
        self.finished.connect(self.shutdown)

    def setup(self):
        root = W.QVBoxLayout(self)
        top = W.QHBoxLayout()
        root.addLayout(top)

        def button(layout, key, handler):
            btn = W.QPushButton(label(key))
            btn.setAutoDefault(False)
            btn.clicked.connect(handler)
            layout.addWidget(btn)
            return btn

        self.split = W.QComboBox()
        for key in SPLITS:
            self.split.addItem(label(key), key)
        top.addWidget(self.split)
        self.capture = button(top, "start", self.toggle)
        self.sequence_btn = button(top, "sequence", self.open_sequence)
        self.motion_btn = button(top, "motion", self.open_motion)
        self.imp = button(top, "import", self.choose_files)
        self.resume = button(top, "open", self.choose_session)
        self.choose = button(top, "templates", self.choose_templates)
        self.choose.setToolTip(str(self.path or ""))
        top.addStretch()
        self.folder = button(top, "folder", self.show_folder)
        if self.settings.get("reference"):
            button(top, "reference", lambda: G.QDesktopServices.openUrl(C.QUrl(self.settings["reference"])))
        self.status = W.QLabel(label("idle"))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        body = W.QHBoxLayout()
        root.addLayout(body, 1)
        self.queue = W.QListWidget()
        self.queue.setFixedWidth(148)
        self.queue.currentRowChanged.connect(self.show_frame)
        body.addWidget(self.queue)
        self.canvas = BoxCanvas()
        self.canvas.names = self.templates.get("folders", {})
        self.canvas.selected.connect(self.selected)
        self.canvas.edited.connect(self.edit)
        self.canvas.removed.connect(self.remove)
        body.addWidget(self.canvas, 1)
        self.details = W.QLabel()
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setWordWrap(True)
        root.addWidget(self.details)
        edit = W.QHBoxLayout()
        root.addLayout(edit)
        self.species = W.QComboBox()
        self.species.setEditable(True)
        self.species.setMinimumWidth(165)
        self.species.setInsertPolicy(W.QComboBox.InsertPolicy.NoInsert)
        self.species.addItems(list(self.templates.get("folders", {})))
        self.species.activated.connect(lambda: self.canvas.setFocus())
        self.species.lineEdit().returnPressed.connect(self.canvas.setFocus)
        self.species.currentTextChanged.connect(self.change_species)
        self.canvas.species = self.species.currentText()
        edit.addWidget(self.species)
        self.occluded = W.QCheckBox(label("occluded"))
        self.occluded.clicked.connect(self.change_occlusion)
        edit.addWidget(self.occluded)
        self.delete = button(edit, "delete", self.remove)
        self.undo = button(edit, "undo", self.revert)
        self.reuse = button(edit, "reuse", self.propagate)
        edit.addStretch()
        self.skip = button(edit, "skip", self.advance)
        self.empty = button(edit, "empty", lambda: self.approve(True))
        self.ok = button(edit, "approve", lambda: self.approve(False))
        self.ok.setStyleSheet("background-color: #126858; color: white; font-size: 13px; padding: 6px;")
        help_text = W.QLabel(label("help"))
        help_text.setWordWrap(True)
        root.addWidget(help_text)

    def keyPressEvent(self, event):
        if self.species.hasFocus() or self.species.lineEdit().hasFocus():
            return super().keyPressEvent(event)
        actions = {Qt.Key.Key_Return: self.ok, Qt.Key.Key_Enter: self.ok,
                   Qt.Key.Key_Delete: self.delete, Qt.Key.Key_Backspace: self.delete,
                   Qt.Key.Key_O: self.occluded, Qt.Key.Key_Space: self.skip}
        action = actions.get(event.key())
        if action is not None:
            if not event.isAutoRepeat():
                action.click()
            return
        super().keyPressEvent(event)

    def controls(self):
        busy = self.timer.isActive()
        ready = self.index >= 0 and not busy
        selected = ready and self.canvas.index >= 0
        self.capture.setText(label("stop" if busy else "start"))
        for widget in (self.split, self.imp, self.resume, self.choose, self.queue):
            widget.setEnabled(not busy)
        self.motion_btn.setEnabled(not busy and bool(config.get("vision.detection.motion")) and bool(self.size_px))
        self.sequence_btn.setEnabled(not busy and bool(config.get("vision.detection.scene")) and bool(self.size_px))
        self.folder.setEnabled(bool(self.session))
        self.canvas.setEnabled(ready)
        self.species.setEnabled(ready)
        self.occluded.setEnabled(selected)
        self.delete.setEnabled(selected)
        self.undo.setEnabled(ready and bool(self.history))
        self.skip.setEnabled(ready)
        self.empty.setEnabled(ready and not self.canvas.objects)
        self.ok.setEnabled(ready and bool(self.canvas.objects))
        self.reuse.setEnabled(ready and self.session.split != "test" and self.previous() is not None)
        if self.session:
            total = len(self.session.frames)
            count = sum(f["approved"] for f in self.session.frames)
            self.details.setText(label("summary", name=self.session.path.name, split=self.session.split,
                                       count=count, total=total, boxes=len(self.canvas.objects)))
        if not self.settings or not self.size_px:
            self.status.setText(label("unsupported"))
            for widget in (self.capture, self.imp, self.resume, self.choose):
                widget.setEnabled(False)

    def open_motion(self):
        from src.gui.dynamic_viewer import MotionViewer
        viewer = MotionViewer(self, self.path)
        viewer.exec()
        viewer.deleteLater()

    def open_sequence(self):
        from src.gui.scene_viewer import SceneViewer
        viewer = SceneViewer(self, self.path)
        viewer.exec()
        viewer.deleteLater()

    def choose_files(self):
        files, _ = W.QFileDialog.getOpenFileNames(self, label("import"), "", "PNG (*.png *.PNG)")
        if files:
            self.begin(files)

    def choose_templates(self):
        path = W.QFileDialog.getExistingDirectory(self, label("templates"), str(self.path or ""))
        if path:
            self.path = Path(path)
            self.choose.setToolTip(path)
            self.status.setText(path)

    def choose_session(self):
        path = W.QFileDialog.getExistingDirectory(self, label("open"), str(self.root))
        if path:
            try:
                self.load_session(ReviewSession.open(Path(path), self.profile, self.size_px))
                self.status.setText(label("idle"))
            except Exception as exc:
                self.error(exc)

    def show_folder(self):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.session.path)))

    def load_session(self, session):
        self.session = session
        self.queue.clear()
        for i in range(len(session.frames)):
            self.queue.addItem(self.row(i))
        self.queue.setCurrentRow(next((i for i, f in enumerate(session.frames) if not f["approved"]), 0))
        self.controls()

    def row(self, i):
        frame = self.session.frames[i]
        return f"{'✓' if frame['approved'] else '○'}   {i+1:03d}    × {len(frame['objects'])}"

    def toggle(self):
        if self.timer.isActive():
            self.stop()
        else:
            self.begin()

    def begin(self, files=None):
        if context.is_running or context.lie_detector_active or config.get("active_profile") != self.profile:
            self.status.setText(label("blocked"))
            return
        self.live = files is None
        self.files = deque(files or [])
        split = self.split.currentData()
        self.notice = label("blind") if split == "test" else ""
        probe = None
        if split != "test":
            try:
                if self.path is None:
                    raise ValueError("No monster template directory configured")
                probe = TemplateProbe(self.path, self.templates, config.get("vision.detection.iou_threshold"))
                self.notice = label("proposals", count=probe.identity["tested_unique"])
            except Exception as exc:
                self.notice = label("manual", reason=str(exc))
        try:
            self.load_session(ReviewSession.create(self.root, self.profile, self.size_px, split))
            self.sampler = Sampler(self.size_px, self.settings, probe)
            self.start = self.fresh = self.next_sample = time.monotonic()
            self.seq = context.latest_frame_seq
            self.window = self.skipped = 0
            self.owned = self.live and not context.is_capturing
            if self.owned:
                engine.start_capture()
            self.timer.start()
            self.controls()
            self.status.setText(label("working") + self.notice)
        except Exception as exc:
            self.stop(str(exc))

    def tick(self):
        try:
            self.collect()
        except Exception as exc:
            self.stop(str(exc))

    def collect(self):
        now = time.monotonic()
        if (context.is_running or context.lie_detector_active or config.get("active_profile") != self.profile
                or (self.live and not context.is_capturing)):
            self.stop(label("blocked"))
            return
        if self.pending:
            if not self.pending.done():
                return
            sample = self.pending.result()
            self.pending = None
            if sample is None:
                self.skipped += 1
            elif self.session.append(sample):
                self.queue.addItem(self.row(len(self.session.frames)-1))
                self.queue.setCurrentRow(len(self.session.frames)-1)
        if not self.live:
            if not self.files:
                self.stop()
            else:
                self.pending = self.pool.submit(self.sampler.prepare, self.files.popleft(), False)
            return
        if now - self.start >= 45 or len(self.session.frames) >= 30:
            self.stop()
            return
        if now - self.fresh > 5:
            self.stop(label("stale"))
            return
        self.status.setText(label("progress", seconds=int(45-(now-self.start)), skipped=self.skipped) + self.notice)
        if now < self.next_sample:
            return
        frame, seq = context.latest_frame, context.latest_frame_seq
        if frame is None or seq <= self.seq:
            return
        identity = context.capture_identity(frame, seq)
        if not identity or not identity[1] or identity[0] < self.start or now-identity[0] > 1:
            return
        if self.window and self.window != identity[1]:
            self.stop(label("changed"))
            return
        self.fresh, self.window = identity
        self.next_sample, self.seq = now + 1, seq
        self.pending = self.pool.submit(self.sampler.prepare, frame.copy())

    def stop(self, reason=""):
        self.timer.stop()
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if self.owned:
            self.owned = False
            engine.stop_capture()
        self.live = False
        if self.session and self.session.frames:
            self.queue.setCurrentRow(0)
        self.status.setText(reason or label("finished", skipped=self.skipped) + self.notice)
        self.controls()

    def shutdown(self, *_):
        if self.timer.isActive() or self.owned:
            self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def error(self, exc):
        self.status.setText(label("error", reason=str(exc)))

    def show_frame(self, i):
        self.history.clear()
        self.index = i
        try:
            if i < 0:
                self.canvas.load(None, [])
            else:
                self.canvas.load(self.session.read(i), self.session.frames[i]["objects"])
        except Exception as exc:
            self.index = -1
            self.canvas.load(None, [])
            self.error(exc)
        self.controls()

    def selected(self, i):
        self.occluded.setChecked(i >= 0 and self.canvas.objects[i]["occluded"])
        if i >= 0:
            name = self.canvas.objects[i]["species"]
            self.species.blockSignals(True)
            if self.species.findText(name) < 0:
                self.species.addItem(name)
            self.species.setCurrentText(name)
            self.species.blockSignals(False)
            self.canvas.species = name
        self.controls()

    def change_species(self, name):
        name = name.strip()
        self.canvas.species = name
        i = self.canvas.index
        if i >= 0 and name and self.canvas.objects[i]["species"] != name:
            self.canvas.objects[i]["species"] = name
            self.edit()

    def change_occlusion(self, value):
        self.canvas.objects[self.canvas.index]["occluded"] = value
        self.edit()

    def remove(self):
        self.canvas.objects.pop(self.canvas.index)
        self.canvas.select(-1)
        self.edit()

    def edit(self, remember=True):
        if remember:
            self.history.append(self.session.frames[self.index]["objects"])
        try:
            self.session.update(self.index, deepcopy(self.canvas.objects))
            self.queue.item(self.index).setText(self.row(self.index))
            self.canvas.update()
            self.controls()
        except Exception as exc:
            self.error(exc)

    def revert(self):
        self.canvas.objects = self.history.pop()
        self.canvas.select(-1)
        self.edit(False)

    def previous(self):
        for i in reversed(range(self.index)):
            frame = self.session.frames[i]
            if frame["approved"] and frame["objects"]:
                return i
        return None

    def propagate(self):
        i = self.previous()
        if i is None or self.session.split == "test":
            return
        try:
            additions = reuse_boxes(self.session.read(i), self.session.read(self.index),
                                    self.session.frames[i]["objects"], self.canvas.objects,
                                    self.settings["reuse_score"])
            if additions:
                self.canvas.objects.extend(additions)
                self.edit()
            self.status.setText(label("added", count=len(additions)))
        except Exception as exc:
            self.error(exc)

    def approve(self, empty):
        try:
            self.session.update(self.index, deepcopy(self.canvas.objects), approve=True, empty=empty)
            self.queue.item(self.index).setText(self.row(self.index))
            self.controls()
            self.advance()
        except Exception as exc:
            self.error(exc)

    def advance(self):
        n = len(self.session.frames)
        for offset in range(1, n):
            i = (self.index + offset) % n
            if not self.session.frames[i]["approved"]:
                self.queue.setCurrentRow(i)
                return
        if self.session.frames[self.index]["approved"]:
            self.status.setText(label("complete"))
        else:
            self.status.setText(label("remaining"))
