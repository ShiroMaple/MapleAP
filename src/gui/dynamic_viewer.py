"""Opt-in V0.6 replay. Reuses the read-only recorder and transport of the frozen viewer."""
import json

from src.core.i18n import tr
from src.gui.qt_compat import QtWidgets as W, Qt
from src.gui.scene_viewer import SceneViewer, Overlay, text, interval
from src.gui.theme import make_ui_font
from src.scene.aggregate import Platform, DensitySettings
from src.scene.dynamic import Seed, replay


def msg(key, **kwargs):
    return tr("motion_viewer."+key, **kwargs)


class Calibration(W.QDialog):
    def __init__(self, parent, sequence):
        super().__init__(parent)
        self.setFont(make_ui_font())
        self.setWindowTitle(msg("title"))
        self.resize(1180, 780)
        layout = W.QVBoxLayout(self)
        self.note = W.QLabel(msg("plate"))
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.image = Overlay()
        self.image.display(sequence.read(0), tracking=True)
        self.image.setCursor(Qt.CursorShape.CrossCursor)
        self.image.picked.connect(self.pick)
        layout.addWidget(self.image, 1)
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        for key, action in (("reset", self.reset), ("auto", self.auto), ("skip", self.skip), ("apply", self.accept)):
            button = W.QPushButton(msg(key))
            button.setAutoDefault(False)
            button.clicked.connect(action)
            bar.addWidget(button)
            if key == "auto":
                self.auto_btn = button
            if key == "skip":
                self.skip_btn = button
            if key == "apply":
                self.apply_btn = button
        self.tolerance = DensitySettings.from_config(parent.config).floor_tolerance
        self.reset()

    def reset(self):
        self.automatic = False
        self.auto_btn.setEnabled(False)
        self.points = []
        self.image.pins = self.points
        self.image.update()
        self.note.setText(msg("plate"))
        self.skip_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)

    def pick(self, x, y):
        x, y = round(x), round(y)
        if len(self.points) >= 3:
            return
        if ((len(self.points) == 1 and x >= self.points[0][0]) or
                (len(self.points) == 2 and (x <= self.points[0][0] or abs(y-self.points[1][1]) > self.tolerance))):
            self.note.setText(msg("invalid"))
            return
        self.points.append((x, y))
        self.note.setText(msg(("left", "right", "ready")[len(self.points)-1]))
        self.image.update()
        self.auto_btn.setEnabled(True)
        self.skip_btn.setEnabled(True)
        self.apply_btn.setEnabled(len(self.points) == 3)

    def auto(self):
        self.automatic = True
        self.skip()

    def skip(self):
        self.points = self.points[:1]
        self.accept()

    def seed(self):
        if len(self.points) == 1:
            return Seed(self.points[0], auto_floor=self.automatic)
        plate, left, right = self.points
        return Seed(plate, (left[0], right[0], round((left[1]+right[1])/2)))


def _run(sequence, seed, templates, notify, cancel):
    result = replay(sequence, seed, templates, notify, cancel)
    if result is not None:
        result["control"] = json.loads((sequence.path/"scene.json").read_text())
    return result


class MotionViewer(SceneViewer):
    def __init__(self, parent, templates):
        from src.core.config import config
        self.config = config
        self.comparing = False
        super().__init__(parent, templates)
        self.setWindowTitle(msg("title"))
        self.status.setText(msg("intro"))
        self.mark.setText(msg("compare"))
        self.clear.hide()
        self.copy.hide()
        self.motion = W.QLabel()
        self.motion.setWordWrap(True)
        self.layout().insertWidget(2, self.motion)
        self.set_modes()

    def set_modes(self):
        for i, key in ((1, "tracked"), (3, "tracked_templates")):
            self.mode.setItemText(i, text(key) if self.comparing else msg(key))

    def begin_mark(self):
        self.pause()
        self.comparing = not self.comparing
        self.set_modes()
        self.mark.setText(msg("back" if self.comparing else "compare"))
        self.show_frame()

    def start_analysis(self, sequence):
        self.timer.stop()
        self.sequence, self.report = sequence, None
        self.comparing = False
        self.mark.setText(msg("compare"))
        self.set_modes()
        self.clear_mark()
        self.info.clear()
        dialog = Calibration(self, sequence)
        try:
            if not dialog.exec():
                self.status.setText(text("cancelled"))
                self.controls()
                return
            seed = dialog.seed()
        finally:
            dialog.deleteLater()
        self.status.setText(msg("stage"))
        self.cancelled.clear()
        self.future = self.pool.submit(_run, sequence, seed, self.templates, self.progress.emit, self.cancelled)
        self.timer.start()
        self.controls()

    def clear_mark(self):
        self.motion.clear()
        super().clear_mark()

    def render(self, i, row, mode):
        if self.comparing and self.report and mode % 2:
            row = self.report["control"]["frames"][i]
        self.current = row
        self.canvas.pins = ()
        self.motion.clear()
        if "player" in row and mode % 2:
            p = row["player"]
            if p["screen"]:
                self.canvas.pins = [p["screen"]]
            self.motion.setText(msg("telemetry", state=msg(p["state"]), dx=row["delta"][0], dy=row["delta"][1],
                                    x=row["offset"][0], y=row["offset"][1], score=p["score"],
                                    vx=round(p["velocity"][0]) if p["velocity"] else "—",
                                    vy=round(p["velocity"][1]) if p["velocity"] else "—")
                                if row["registered"] else msg("unregistered"))
        super().render(i, row, mode)

    def show_density(self, i, stream, tracked):
        ref = self.current.get("reference")
        if not tracked or not ref:
            super().show_density(i, stream, tracked)
            return
        cfg = DensitySettings(**self.report["density_settings"]) if self.report else DensitySettings.from_config(self.config)
        data = stream["density"]
        self.canvas.reference = Platform(**ref), cfg
        self.canvas.projections = data["projections"]
        floor = data["platform"]
        groups = []
        for key in ("left", "right"):
            g = floor[key]
            groups.append(text(key+"_group", n=g["observed"], extra=g["inferred"],
                               nearest="—" if g["nearest_px"] is None else f'{g["nearest_px"]:.0f}px',
                               closing=g["closing"] if g["closing"] is not None else "—",
                               entering=g["entering"] if g["entering"] is not None else "—", strength=g["strength"]))
        self.density.setText("    ".join(groups))
        self.zones.setText(text("distribution", count=interval(floor), seen=floor["in_range"],
                                confirmed=floor["confirmed_in_range"], seconds=cfg.horizon_sec))
        for key, cell in self.cells.items():
            future = interval(floor["forecast"][key]) if floor["forecast"] else "—"
            cell.setText(f'{text(key)}  {interval(floor["zones"][key])} → {future}')
            cell.show()
