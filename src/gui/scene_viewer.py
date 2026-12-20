"""Fixed-view V0.5 recording and comparison, opened inside the modal sample workspace."""
from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import threading
import time

from src.capture.scene_sequence import Recorder, Sequence
from src.core.config import config
from src.core.context import context
from src.core.i18n import tr
from src.core.paths import resolve_writable_path
from src.engine import engine
from src.gui.qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt, Signal
from src.gui.theme import make_ui_font
from src.scene.aggregate import DensitySettings, Platform, ZONES, aggregate, fixed_segment
from src.scene.replay import analyze


def text(key, **kwargs):
    return tr("scene_viewer." + key, **kwargs)


def interval(group):
    n, extra = group["observed"], group["inferred"]
    return f"{n}–{n+extra}" if extra else str(n)


class Overlay(W.QWidget):
    picked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 300)
        self.image = G.QImage()
        self.layers = []
        self.tracking = False
        self.pins = ()
        self.reference = None
        self.projections = ()

    def mousePressEvent(self, event):
        if self.image.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = event.position().x() - (self.width()-size.width())/2
        y = event.position().y() - (self.height()-size.height())/2
        if 0 <= x < size.width() and 0 <= y < size.height():
            self.picked.emit(x*self.image.width()/size.width(), y*self.image.height()/size.height())

    def draw_density(self, p, sx, sy):
        if self.reference:
            ref, cfg = self.reference
            y = ref.feet*sy
            p.setPen(G.QPen(G.QColor("#76ddff"), 2))
            p.drawLine(C.QPointF(ref.left*sx, y), C.QPointF(ref.right*sx, y))
            for multiple in (-cfg.near_multiple, -1, 0, 1, cfg.near_multiple):
                x = ref.x + multiple*cfg.reach
                if ref.left <= x <= ref.right:
                    p.drawLine(C.QPointF(x*sx, y+5), C.QPointF(x*sx, y-(30 if multiple else 56)))
            left, right = max(ref.left, ref.x-cfg.reach), min(ref.right, ref.x+cfg.reach)
            p.fillRect(C.QRectF(left*sx, y-12, (right-left)*sx, 12), G.QColor(118, 221, 255, 110))
        for x, y in self.pins:
            p.setPen(G.QPen(G.QColor("#76ddff"), 2))
            p.drawEllipse(C.QPointF(x*sx, y*sy), 5, 5)
        for point in self.projections:
            if point["future_x"] == point["x"] or (self.reference and not point.get("future_zone")):
                continue
            x, future, y = point["x"]*sx, point["future_x"]*sx, point["feet"]*sy
            style = Qt.PenStyle.SolidLine if point["observed"] else Qt.PenStyle.DashLine
            end = future - (6 if future > x else -6)
            head = G.QPolygonF([C.QPointF(end, y-5), C.QPointF(future, y), C.QPointF(end, y+5)])
            for color, width in (("#241635", 6), ("#e1aaff", 3)):
                p.setPen(G.QPen(G.QColor(color), width, style))
                p.drawLine(C.QPointF(x, y), C.QPointF(future, y))
                p.setPen(G.QPen(G.QColor(color), width))
                p.drawPolyline(head)

    def display(self, image, layers=(), tracking=False):
        h, w = image.shape[:2]
        self.image = G.QImage(image.data, w, h, image.strides[0], G.QImage.Format.Format_BGR888).copy()
        self.layers, self.tracking = layers, tracking
        self.update()

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#10161d"))
        p.setFont(make_ui_font(pixel_size=13, bold=True))
        if self.image.isNull():
            p.setPen(G.QColor("#dae1ed"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text("empty"))
            return
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        p.translate((self.width()-size.width())/2, (self.height()-size.height())/2)
        p.drawImage(C.QRectF(0, 0, size.width(), size.height()), self.image)
        sx, sy = size.width()/self.image.width(), size.height()/self.image.height()
        p.setClipRect(0, 0, size.width(), size.height())
        tags = []
        for obj in self.layers:
            l, t, r, b = obj["box"]
            state = obj.get("state", "direct")
            color = G.QColor({"tentative": "#bdc5ce", "predicted": "#ffc957",
                              "partial": "#ffc957", "masked": "#ffba65", "occluded": "#ff9967"}.get(state, "#4affcc"))
            style = Qt.PenStyle.SolidLine if obj.get("observed", True) else Qt.PenStyle.DashLine
            p.setPen(G.QPen(color, 2, style))
            p.drawRect(C.QRectF(l*sx, t*sy, (r-l)*sx, (b-t)*sy))
            if self.tracking:
                points = [C.QPointF(x*sx, y*sy) for x, y in obj["trail"]]
                if len(points) > 1:
                    p.drawPolyline(G.QPolygonF(points))
                label = f"#{obj['id']}  L{obj['band']}  {obj['strength']:.0%}"
                if not obj["observed"]:
                    label += f"  +{obj['age']:.2f}s"
                    if state == "masked":
                        label += " HUD"
                    elif state == "partial":
                        label += " " + text("partial")
                elif state == "tentative":
                    label += " ?"
            else:
                label = f"{obj.get('species', 'mob')}  {obj['score']:.0%}"
            w = p.fontMetrics().horizontalAdvance(label)+8
            tag = C.QRectF(max(0, min(l*sx, size.width()-w)), max(0, t*sy-20), w, 19)
            # Stagger labels when several mobs overlap. Keep a line back to the box.
            for _ in range(len(tags)):
                if not any(tag.intersects(old) for old, *_ in tags):
                    break
                tag.translate(0, -21 if t*sy > size.height()/2 or t*sy > 120 else 21)
            tag.moveTop(max(0, min(tag.top(), size.height()-tag.height())))
            if abs(tag.bottom()-t*sy) > 3:
                p.setPen(G.QPen(color, 1))
                p.drawLine(C.QPointF((l+r)*sx/2, t*sy), tag.center())
            tags.append((tag, label, color))
        if self.tracking:
            self.draw_density(p, sx, sy)
        for tag, label, color in tags:
            p.fillRect(tag, G.QColor("#10161d"))
            p.setPen(color)
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)


class SceneViewer(W.QDialog):
    progress = Signal(int, object)

    def __init__(self, parent, templates):
        super().__init__(parent)
        self.profile = config.get("active_profile")
        self.size_px = config.get("vision.detection.mob_appearance.frame_size")
        self.templates = templates
        self.root = Path(resolve_writable_path("captures/sequences")).resolve()/self.profile
        self.recorder = self.future = self.sequence = self.report = None
        self.owned = self.playing = self.closing = False
        self.cancelled = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.setWindowTitle(text("title"))
        self.setFont(make_ui_font())
        self.resize(1200, 800)
        root = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        root.addLayout(bar)

        def button(layout, key, action):
            item = W.QPushButton(text(key))
            item.setAutoDefault(False)
            item.clicked.connect(action)
            layout.addWidget(item)
            return item

        self.record = button(bar, "record", self.toggle)
        self.open = button(bar, "open", self.choose)
        self.folder = button(bar, "folder", self.reveal)
        bar.addStretch()
        self.mode = W.QComboBox()
        for key in ("control", "tracked", "templates", "tracked_templates"):
            self.mode.addItem(text(key))
        self.mode.currentIndexChanged.connect(self.show_frame)
        bar.addWidget(self.mode)
        self.status = W.QLabel(text("intro"))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.canvas = Overlay()
        root.addWidget(self.canvas, 1)
        self.canvas.picked.connect(self.pick)
        self.segment = self.reference = self.picking = None
        strip = W.QHBoxLayout()
        root.addLayout(strip)
        self.mark = button(strip, "mark", self.begin_mark)
        self.clear = button(strip, "clear_mark", self.clear_mark)
        self.copy = button(strip, "copy_span", self.copy_span)
        self.density = W.QLabel()
        self.density.setWordWrap(True)
        strip.addWidget(self.density, 1)
        self.zones = W.QLabel()
        self.zones.setWordWrap(True)
        self.zones.setFont(make_ui_font(pixel_size=14, bold=True))
        bins = W.QHBoxLayout()
        root.addLayout(bins)
        bins.addWidget(self.zones)
        self.cells = {}
        for key in ZONES:
            label = W.QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setFont(make_ui_font(pixel_size=13, bold=True))
            label.hide()
            bins.addWidget(label, 1)
            self.cells[key] = label
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        nav = W.QHBoxLayout()
        root.addLayout(nav)
        self.prev = button(nav, "previous", lambda: self.seek(-1))
        self.play = button(nav, "play", self.toggle_play)
        self.next = button(nav, "next", lambda: self.seek(1))
        self.slider = W.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.show_frame)
        nav.addWidget(self.slider, 1)
        legend = W.QLabel(text("legend"))
        legend.setWordWrap(True)
        root.addWidget(legend)
        self.timer = C.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.progress.connect(self.on_progress)
        self.finished.connect(self.shutdown)
        self.controls()

    def controls(self):
        busy = self.recorder is not None or self.future is not None
        self.record.setText(text("stop" if busy else "record"))
        self.open.setEnabled(not busy)
        self.folder.setEnabled(self.sequence is not None)
        for widget in (self.prev, self.play, self.next, self.slider, self.mode):
            widget.setEnabled(not busy and self.report is not None)
        self.play.setText(text("pause" if self.playing else "play"))
        tracked = self.report is not None and self.mode.currentIndex() % 2 == 1
        self.mark.setEnabled(tracked and not busy and self.picking is None)
        self.clear.setEnabled(self.reference is not None or self.picking is not None)
        self.copy.setEnabled(bool(tracked and self.canvas.reference and not busy))
        if self.picking is not None:
            for widget in (self.prev, self.play, self.next, self.slider, self.mode):
                widget.setEnabled(False)

    def copy_span(self):
        start, end = self.segment
        rows = self.report["frames"]
        labels = dict(sequence_sha256=self.report["sequence_sha256"], platform=asdict(self.reference),
                      spans=[dict(first=rows[start]["seq"], last=rows[end-1]["seq"], count=None, occupied=None)])
        W.QApplication.clipboard().setText(json.dumps(labels, indent=2))

    def clear_mark(self):
        self.reference = self.segment = self.picking = self.canvas.reference = None
        self.canvas.pins = self.canvas.projections = ()
        self.canvas.unsetCursor()
        self.density.clear()
        self.zones.clear()
        for cell in self.cells.values():
            cell.hide()
        self.show_frame()

    def begin_mark(self):
        self.pause()
        segment = fixed_segment(self.report["frames"], self.slider.value())
        if segment is None:
            self.density.setText(text("unstable"))
            return
        self.clear_mark()
        self.segment = segment
        self.picking = []
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.density.setText(text("pick_left"))
        self.controls()

    def pick(self, x, y):
        if self.picking is None:
            return
        pins = self.picking
        tolerance = self.report["density_settings"]["floor_tolerance"]
        if pins and (abs(y-pins[0][1]) > tolerance or x <= pins[0][0]
                     or (len(pins) == 2 and (x >= pins[1][0] or abs(y-pins[1][1]) > tolerance))):
            self.density.setText(text("invalid_mark") + " " + text("pick_right" if len(pins)==1 else "pick_feet"))
            return
        pins.append((x, y))
        self.canvas.pins = pins
        self.canvas.update()
        if len(pins) < 3:
            self.density.setText(text("pick_right" if len(pins)==1 else "pick_feet"))
            return
        self.reference = Platform(pins[0][0], pins[1][0], x, y)
        self.picking = None
        self.canvas.pins = ()
        self.canvas.unsetCursor()
        self.show_frame()

    def show_density(self, i, stream, tracked):
        self.canvas.reference = None
        self.canvas.projections = ()
        self.zones.clear()
        if not tracked or not (self.reference and self.segment[0] <= i < self.segment[1]):
            for cell in self.cells.values():
                cell.hide()
        if not tracked:
            self.density.clear()
            return
        cfg = DensitySettings(**self.report["density_settings"]) if self.report else DensitySettings.from_config(config)
        if self.reference and self.segment[0] <= i < self.segment[1]:
            self.canvas.reference = self.reference, cfg
            data = aggregate(stream["tracks"], cfg, self.reference)
        else:
            data = stream["density"]
        self.canvas.projections = data["projections"]
        floor = data["platform"]
        if floor is None:
            group = data["screen"]
            self.density.setText(text("unknown", count=interval(group), left=group["moving_left"],
                                      right=group["moving_right"], seconds=cfg.horizon_sec))
            return

        def side(key):
            g = floor[key]
            nearest = "–" if g["nearest_px"] is None else f'{g["nearest_px"]:.0f}px'
            return text(key+"_group", n=g["observed"], extra=g["inferred"], nearest=nearest,
                        closing=g["closing"], entering=g["entering"], strength=g["strength"])

        self.density.setText("     ".join([side("left"), side("right")]))
        self.zones.setText(text("distribution", count=interval(floor), seen=floor["in_range"],
                                confirmed=floor["confirmed_in_range"], seconds=cfg.horizon_sec))
        for key, cell in self.cells.items():
            now, future = floor["zones"][key], floor["forecast"][key]
            color = "#185349" if now["observed"] else "#614426" if now["inferred"] else "#29333f"
            cell.setStyleSheet(f"background-color: {color}; color: #f5f7fb; padding: 5px; border-radius: 4px;")
            cell.setText(f"{text(key)}  {interval(now)} → {interval(future)}")
            cell.show()

    def reveal(self):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.sequence.path)))

    def choose(self):
        self.pause()
        path = W.QFileDialog.getExistingDirectory(self, text("open"), str(self.root))
        if path:
            try:
                self.start_analysis(Sequence(Path(path), self.profile, self.size_px))
            except Exception as exc:
                self.status.setText(str(exc))

    def blocked(self):
        return context.is_running or context.lie_detector_active or config.get("active_profile") != self.profile

    def toggle(self):
        if self.future:
            self.cancelled.set()
            return
        if self.recorder:
            self.stop("manual")
            return
        if self.blocked():
            self.status.setText(tr("mob_studio.blocked"))
            return
        self.pause()
        self.sequence = self.report = None
        self.clear_mark()
        self.info.clear()
        self.canvas.image = G.QImage()
        self.canvas.update()
        try:
            self.recorder = Recorder(self.root, self.profile, self.size_px)
            context.attach_recorder(self.recorder)
            self.owned = not context.is_capturing
            if self.owned:
                engine.start_capture()
            self.status.setText(text("waiting"))
            self.timer.start()
            self.controls()
        except Exception as exc:
            self.stop(str(exc), replay=False)

    def stop(self, reason, replay=True):
        self.timer.stop()
        recorder, self.recorder = self.recorder, None
        if recorder:
            context.detach_recorder(recorder)
        try:
            if self.owned:
                self.owned = False
                engine.stop_capture()
        finally:
            try:
                if recorder:
                    self.sequence = recorder.finish(reason)
                    reason = recorder.reason
                if self.sequence and replay and reason in ("manual", "limit", "duration"):
                    self.start_analysis(self.sequence)
                else:
                    key = "scene_viewer.stop_" + reason
                    detail = tr(key)
                    self.status.setText(text("stopped", reason=reason if detail == key else detail))
            except Exception as exc:
                self.status.setText(str(exc))
            self.controls()

    def start_analysis(self, sequence):
        self.sequence, self.report = sequence, None
        self.clear_mark()
        self.info.clear()
        self.status.setText(text("analyzing", index=0, count=len(sequence.frames)))
        self.cancelled.clear()
        self.future = self.pool.submit(analyze, sequence, self.templates, self.progress.emit, self.cancelled)
        self.timer.start()
        self.controls()

    def on_progress(self, index, row):
        if self.closing or not self.future or self.cancelled.is_set():
            return
        self.status.setText(text("analyzing", index=index+1, count=len(self.sequence.frames)))
        if index % 4 == 0:
            self.render(index, row, 3 if "external" in row["streams"] else 1)

    def tick(self):
        if self.recorder:
            reason, count = self.recorder.status(time.monotonic())
            if self.blocked() or not context.is_capturing:
                self.stop("blocked", replay=False)
            elif reason:
                self.stop(reason)
            elif count:
                self.status.setText(text("recording", count=count))
                image = context.latest_frame
                if image is not None:
                    self.canvas.display(image)
        elif self.future and self.future.done():
            self.timer.stop()
            future, self.future = self.future, None
            try:
                self.report = future.result()
                if self.report is None:
                    self.status.setText(text("cancelled"))
                    return
                stats = self.report["stats"]
                self.times = [f["captured"] for f in self.sequence.frames]
                self.slider.blockSignals(True)
                self.mode.blockSignals(True)
                self.slider.setRange(0, len(self.times)-1)
                for i in (2, 3):
                    self.mode.model().item(i).setEnabled("external" in stats)
                self.mode.setCurrentIndex(3 if "external" in stats else 1)
                self.slider.setValue(0)
                self.slider.blockSignals(False)
                self.mode.blockSignals(False)
                self.show_frame()
                reason = self.sequence.meta["stop"]
                stopped = text("stop_" + reason) if reason in ("duration", "manual", "limit") else reason
                summary = text("summary", count=len(self.times), seconds=self.times[-1]-self.times[0],
                               name=self.sequence.path.name, stop=stopped)
                self.status.setText(summary + "  " + " ".join(self.report["warnings"]))
            except Exception as exc:
                self.report = None
                self.status.setText(str(exc))
            finally:
                self.controls()
        elif self.playing:
            index = bisect_right(self.times, time.monotonic()-self.origin)-1
            self.slider.setValue(max(0, index))
            if index >= len(self.times)-1:
                self.pause()

    def render(self, i, row, mode):
        stream = row["streams"]["external" if mode >= 2 else "v0.3"]
        tracked = bool(mode % 2)
        try:
            self.show_density(i, stream, tracked)
            self.canvas.display(self.sequence.read(i), stream["tracks" if tracked else "direct"], tracked)
        except Exception as exc:
            self.info.setText(str(exc))
            self.cancelled.set()
            if self.playing:
                self.pause()
            return
        counts = [f"L{j+1} {len(b['observed'])}+{len(b['inferred'])}"
                  for j, b in enumerate(stream["bands"])] if tracked else []
        inferred = sum(not t["observed"] for t in stream["tracks"]) if tracked else 0
        self.info.setText(text("frame", index=i+1, seq=row["seq"],
                               elapsed=row["captured"]-self.sequence.frames[0]["captured"],
                               direct=len(stream["direct"]), predicted=inferred,
                               view=text(row["view"]), bands="   ".join(counts),
                               resets="↺" if stream["reset"] and i else ""))

    def show_frame(self, *_):
        if self.report:
            i = self.slider.value()
            self.render(i, self.report["frames"][i], self.mode.currentIndex())
        self.controls()

    def seek(self, step):
        self.pause()
        self.slider.setValue(self.slider.value()+step)

    def toggle_play(self):
        if self.playing:
            self.pause()
            return
        if self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.playing = True
        self.origin = time.monotonic()-self.times[self.slider.value()]
        self.timer.start()
        self.controls()

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.controls()

    def shutdown(self, *_):
        self.closing = True
        self.timer.stop()
        self.cancelled.set()
        if self.recorder:
            self.stop("closed", replay=False)
        self.pool.shutdown(wait=True, cancel_futures=True)
