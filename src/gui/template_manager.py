"""Profile-scoped monster, item and pet templates from saved media."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.gui.patrol_theme import MOON, Theme, tone, window_close_button
from src.gui.qt_compat import Qt, QtCore as C, QtGui as G, QtWidgets as W
from src.gui.template_canvas import FrameCanvas, SpritePreview, pixmap
from src.gui.template_labels import text
from src.gui.template_pixels import (
    bgra, best_match, cutout, encode_hunger, encode_pose, hunger_crop, match_hunger, read_pose,
    similarity, thumbnail,
)
from src.gui.template_sources import FILE_FILTER, MediaSource, discover_sources
from src.gui.theme import _ensure_offscreen_fonts, make_ui_font

_STATES = ("candidate", "verified", "disabled", "excluded")
_PROFILES = ("mscw", "classic_cn")
_ERRORS = (ValueError, OSError, cv2.error)


def _button(key, action):
    button = W.QPushButton(text(key))
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.clicked.connect(action)
    return button


def _combo(keys=()):
    combo = W.QComboBox()
    for key in keys:
        combo.addItem(text(key), key)
    return combo


def _row(layout, *widgets):
    row = W.QHBoxLayout()
    for widget in widgets:
        if isinstance(widget, tuple):
            row.addWidget(*widget)
        elif widget is None:
            row.addStretch()
        else:
            row.addWidget(widget)
    layout.addLayout(row)


def _caption(title="", bold=False):
    label = W.QLabel(title)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setFont(make_ui_font(pixel_size=14 if bold else 13, bold=bold))
    return label


def _flexible(widget):
    widget.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
    return widget


class TemplateManagerWindow(W.QMainWindow):
    def __init__(self, profile: str, parent=None, *, library=None, source_roots=None):
        super().__init__(parent, Qt.WindowType.Window)
        _ensure_offscreen_fonts(W.QApplication.instance())
        if profile not in _PROFILES:
            raise ValueError(f"Unknown template profile: {profile}")
        self._use_packaged_pets = library is None
        if library is None:
            from src.core.template_library import TemplateLibrary
            library = TemplateLibrary()
        self.library = library
        if isinstance(source_roots, (str, Path)):
            source_roots = [source_roots]
        self.roots = None if source_roots is None else tuple(source_roots)
        self.external = []
        self.entries = []
        self.library_error = ""
        self.visible_entries = []
        self.source = self.frame = self.crop = None
        self.provenance = ""
        self.setWindowTitle(text("title"))
        self.setFont(make_ui_font())
        self.resize(1160, 800)
        self._build(profile)
        self.apply_theme(getattr(getattr(parent, "appearance", None), "theme", MOON))
        self.refresh_sources()
        self.reload_library()

    @property
    def profile(self):
        return self.versions.currentData()

    @property
    def kind(self):
        return self.categories.currentData()

    @property
    def entry(self):
        index = self.assets.currentRow()
        return self.visible_entries[index] if 0 <= index < len(self.visible_entries) else None

    def select_category(self, kind, *, profile=None):
        """Open a category for this client without changing the host's game profile."""
        target = self.versions.findData(self.profile if profile is None else profile)
        category = self.categories.findData(kind)
        if min(target, category) < 0:
            raise ValueError("Unknown template category or profile")
        if (target, category) == (self.versions.currentIndex(), self.categories.currentIndex()):
            return
        with C.QSignalBlocker(self.versions), C.QSignalBlocker(self.categories):
            self.versions.setCurrentIndex(target)
            self.categories.setCurrentIndex(category)
        self._switch()

    def _build(self, profile):
        root = W.QWidget()
        self.setCentralWidget(root)
        layout = W.QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 10)
        heading = _caption(text("title"))
        heading.setObjectName("managerTitle")
        heading.setFont(make_ui_font(pixel_size=20, bold=True))
        self.versions = _combo(_PROFILES)
        self.versions.setCurrentIndex(self.versions.findData(profile))
        self.categories = _combo(("monster", "item", "pet_hungry"))
        hint = _flexible(_caption(text("separate")))
        hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        hint.setToolTip(hint.text())
        self.close_button = window_close_button(self)
        _row(layout, heading, self.versions, self.categories, (hint, 1), self.close_button)
        body = W.QHBoxLayout()
        layout.addLayout(body, 1)
        side = W.QFrame()
        side.setObjectName("library")
        side.setMinimumWidth(272)
        side.setMaximumWidth(350)
        body.addWidget(side, 3)
        self._library_panel(W.QVBoxLayout(side))
        work = W.QVBoxLayout()
        body.addLayout(work, 8)
        self._media_panel(work)
        self._editor_panel(work)
        self.notice = _flexible(_caption())
        self.notice.setMinimumHeight(21)
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.notice)
        self.versions.currentIndexChanged.connect(self._switch)
        self.categories.currentIndexChanged.connect(self._switch)
        self.notice.setObjectName("managerNotice")

    def apply_theme(self, theme: Theme):
        self.setObjectName("templateManager")
        self.setPalette(theme.palette())
        self.setStyleSheet(f"""
            QMainWindow#templateManager {{ background: {theme.desk}; color: {theme.text}; }}
            QLabel#managerTitle {{ font-size: 20px; font-weight: bold; color: {theme.text}; }}
            QFrame#library, QFrame#editor {{ background: {theme.panel}; border-radius: 9px;
                                            border: 1px solid {theme.line}; }}
            QListWidget {{ border: 1px solid {theme.line}; background: {theme.panel};
                           color: {theme.text}; border-radius: 6px; }}
            QListWidget::item {{ padding: 5px 4px; border-bottom: 1px solid {theme.line}; }}
            QListWidget::item:selected {{ background: {theme.tint}; color: {theme.accent}; }}
            QPushButton {{ padding: 5px 9px; border: 1px solid {theme.rim}; border-radius: 6px; }}
            QPushButton:hover {{ background: {theme.tint}; color: {theme.accent}; }}
            QPushButton:disabled {{ color: {theme.disabled}; border-color: {theme.line}; }}
            QPushButton#save:enabled {{ background: {theme.solid}; border-color: {theme.accent};
                                        color: {theme.on_solid}; }}
            QLineEdit, QComboBox, QSpinBox {{ min-height: 25px; }}
            QLabel#managerNotice {{ color: {theme.good}; }}
            QLabel#managerNotice[tone=warn] {{ color: {theme.warn}; }}
        """)

    def _library_panel(self, side):
        self.count = _caption("", True)
        _row(side, self.count, None, _button("refresh", lambda: self.reload_library()))
        self.search = W.QLineEdit()
        self.search.setPlaceholderText(text("search"))
        self.search.setClearButtonEnabled(True)
        self.state_filter = _combo(("all", *_STATES))
        _row(side, (self.search, 1), self.state_filter)
        self.assets = W.QListWidget()
        self.assets.setIconSize(C.QSize(42, 42))
        self.assets.setMinimumHeight(80)
        self.assets.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.addWidget(self.assets, 3)
        self.poses = _flexible(_combo())
        self.pose_match = _button("match_pose", lambda: self._match(self.pose_preview))
        _row(side, (self.poses, 1), self.pose_match)
        self.pose_preview = SpritePreview(text("empty_pose"))
        self.pose_preview.setMaximumHeight(147)
        side.addWidget(self.pose_preview, 1)
        self.state = _combo(_STATES)
        self.apply_state = _button("apply", self._apply_state)
        _row(side, (self.state, 1), self.apply_state)
        self.evidence = W.QLineEdit()
        self.evidence.setPlaceholderText(text("evidence"))
        side.addWidget(self.evidence)
        self.pet_use = _button("pet_use", self._toggle_hunger)
        self.pet_use.hide()
        side.addWidget(self.pet_use)
        self.search.textChanged.connect(self._filter)
        self.state_filter.currentIndexChanged.connect(self._filter)
        self.assets.currentRowChanged.connect(self._select_entry)
        self.poses.currentIndexChanged.connect(self._preview_pose)
        self.state.currentIndexChanged.connect(self._state_controls)

    def _media_panel(self, work):
        self.sources = _flexible(_combo())
        self.sources.setPlaceholderText(text("none"))
        _row(work, _caption(text("source"), True), (self.sources, 1),
             _button("refresh", self.refresh_sources), _button("file", self._open_file),
             _button("folder", self._open_folder))
        self.canvas = FrameCanvas(text("none"))
        self.canvas.selected.connect(self._select_crop)
        work.addWidget(self.canvas, 1)
        self.frame_label = _flexible(_caption())
        self.select_all = _button("full", self._full_crop)
        self.crop_tip = _caption(text("help"))
        _row(work, (self.frame_label, 1), self.crop_tip,
             _button("fit", self.canvas.fit), self.select_all)
        self.position = W.QSpinBox()
        self.position.setKeyboardTracking(False)
        self.slider = W.QSlider(Qt.Orientation.Horizontal)
        self.slider.setTracking(False)
        self.prev = _button("prev", self.position.stepDown)
        self.next = _button("next", self.position.stepUp)
        _row(work, self.prev, (self.slider, 1), self.position, self.next)
        self.sources.currentIndexChanged.connect(self._open_source)
        self.slider.valueChanged.connect(self.position.setValue)
        self.position.valueChanged.connect(self._show_frame)

    def _editor_panel(self, work):
        editor = W.QFrame()
        editor.setObjectName("editor")
        work.addWidget(editor)
        row = W.QHBoxLayout(editor)
        preview = W.QVBoxLayout()
        row.addLayout(preview, 1)
        self.draft = SpritePreview(text("empty_crop"), editable=True)
        self.draft.setMinimumWidth(142)
        preview.addWidget(self.draft, 1)
        self.edit_tip = _caption(text("edit"))
        preview.addWidget(self.edit_tip, alignment=Qt.AlignmentFlag.AlignCenter)
        controls = W.QVBoxLayout()
        row.addLayout(controls, 3)
        self.draft_label = _flexible(_caption())
        self.find = _button("find", self._find_similar)
        self.draft_match = _button("match_crop", lambda: self._match(self.draft))
        _row(controls, _caption(text("editor"), True), (self.draft_label, 1), self.find, self.draft_match)
        self.method = _combo(("auto", "edge", "raw"))
        self.tolerance = W.QSpinBox()
        self.tolerance.setRange(0, 255)
        self.tolerance.setValue(16)
        self.tolerance.setPrefix(text("tolerance") + " ")
        self.tolerance.setKeyboardTracking(False)
        self.brush = W.QSpinBox()
        self.brush.setRange(1, 64)
        self.brush.setValue(self.draft.brush_size)
        self.brush.setPrefix(text("brush") + " ")
        self.undo = _button("undo", self.draft.undo)
        _row(controls, (self.method, 1), self.tolerance, self.brush, self.undo)
        self.pet_tip = _flexible(_caption(text("pet_review")))
        self.pet_tip.setToolTip(text("pet_review"))
        self.pet_tip.hide()
        controls.addWidget(self.pet_tip)
        self.name = W.QLineEdit()
        self.name.setPlaceholderText(text("name"))
        self.asset_id = W.QLineEdit()
        self.asset_id.setPlaceholderText(text("id"))
        self.append = W.QCheckBox(text("append"))
        _row(controls, self.append, (self.name, 3), (self.asset_id, 4))
        self.info = _flexible(_caption())
        self.save = _button("save", self._save)
        self.save.setObjectName("save")
        self.save.setToolTip(text("pending"))
        _row(controls, (self.info, 1), self.save)
        self.method.currentIndexChanged.connect(self._remask)
        self.tolerance.valueChanged.connect(self._remask)
        self.brush.valueChanged.connect(lambda px: setattr(self.draft, "brush_size", px))
        self.draft.edited.connect(self._edited)
        self.append.toggled.connect(self._append_mode)
        self.name.textChanged.connect(self._controls)
        self.asset_id.textChanged.connect(self._controls)
        self._remask()

    def _message(self, message="", error=False):
        if self.library_error:
            message, error = self.library_error, True
        self.notice.setText(message)
        self.notice.setToolTip(message)
        tone(self.notice, "warn" if error else "good")

    def _switch(self):
        pet = self.kind == "pet_hungry"
        self.pet_use.setVisible(pet)
        self.pet_tip.setVisible(pet)
        for control in (self.method, self.tolerance, self.brush, self.undo):
            control.setVisible(not pet)
        self.edit_tip.setText(text("pet_raw" if pet else "edit"))
        self.crop_tip.setText(text("pet_help" if pet else "help"))
        self.draft.setCursor(Qt.CursorShape.ArrowCursor if pet else Qt.CursorShape.CrossCursor)
        with C.QSignalBlocker(self.search), C.QSignalBlocker(self.state_filter):
            self.search.clear()
            self.state_filter.setCurrentIndex(0)
        self.crop = None
        self.canvas.box.setRect(C.QRectF())
        self.canvas.hit.setRect(C.QRectF())
        self._remask()
        self.name.clear()
        self.asset_id.clear()
        self._message()
        if pet and self._use_packaged_pets:
            try:
                self.library.import_pet_candidates(self.profile)
            except _ERRORS as exc:
                self.reload_library()
                self._message(str(exc), error=True)
                return
        self.reload_library()

    def _read_entries(self):
        try:
            rows = [e for e in self.library.entries(self.profile) if e["kind"] == self.kind]
        except _ERRORS as exc:
            # A damaged library must never be mistaken for a new, empty library.
            self.library_error = str(exc) or type(exc).__name__
            self._message()
            return []
        if self.library_error:
            self.library_error = ""
            self._message()
        return rows

    def reload_library(self, select_id=None):
        self.entries = self._read_entries()
        self._filter(select_id=select_id)

    def _can_write(self, asset_id):
        # A standalone package can be replaced while this window is open.
        # Never apply an old verification or append to a different set of poses.
        current = self._read_entries()
        before = next((e for e in self.entries if e["id"] == asset_id), None)
        after = next((e for e in current if e["id"] == asset_id), None)
        if not self.library_error and before == after:
            return True
        self.entries = current
        self._filter(select_id=asset_id)
        self._message(text("changed"), True)
        return False

    def _filter(self, *_args, select_id=None):
        query = self.search.text().strip().casefold()
        state = self.state_filter.currentData()
        self.visible_entries = [e for e in self.entries if (state == "all" or state == e["status"])
                                and query in (e["name"] + " " + e["id"]).casefold()]
        self.count.setText(f"{text('library')}   {len(self.visible_entries)} / {len(self.entries)}")
        selected = 0
        with C.QSignalBlocker(self.assets):
            self.assets.clear()
            for i, e in enumerate(self.visible_entries):
                label = text(e["status"])
                if e.get("active_sha256"):
                    label += "  ·  " + text("pet_active")
                    if select_id is None:
                        selected = i
                item = W.QListWidgetItem(f"{e['name']}  ·  {len(e['poses'])}\n{e['id']}   {label}")
                item.setToolTip(item.text())
                if e["poses"]:
                    try:
                        item.setIcon(G.QIcon(pixmap(self._read_pose(e["poses"][0]))))
                    except _ERRORS as exc:
                        item.setToolTip(str(exc))
                self.assets.addItem(item)
                if e["id"] == select_id:
                    selected = i
            self.assets.setCurrentRow(selected)
        self._select_entry()

    def _select_entry(self):
        self.append.setChecked(False)
        self.append.setEnabled(bool(self.entry and not self.entry.get("error")))
        self.evidence.clear()
        evidence = self.entry.get("evidence") if self.entry else ""
        self.evidence.setToolTip(evidence or text("evidence"))
        self.evidence.setPlaceholderText(evidence or text("evidence"))
        with C.QSignalBlocker(self.poses):
            self.poses.clear()
            if self.entry:
                for pose in self.entry["poses"]:
                    active = self.entry.get("active_sha256") == pose["sha256"]
                    self.poses.addItem((text("pet_active") + " · " if active else "") + pose["name"], pose)
                    if active:
                        self.poses.setCurrentIndex(self.poses.count() - 1)
                self.state.setCurrentIndex(self.state.findData(self.entry["status"]))
        self._state_controls()
        self._preview_pose()
        if self.entry and self.entry.get("error"):
            self._message(self.entry["error"], True)

    def _read_pose(self, pose):
        key = pose.get("background_bgr") if self.kind == "monster" else None
        return read_pose(pose["path"], key)

    def _preview_pose(self):
        self.pose_preview.reset(None)
        pose = self.poses.currentData()
        self.poses.setToolTip((pose.get("source") or pose["path"]) if pose else "")
        self.canvas.hit.setRect(C.QRectF())
        self.info.clear()
        if pose:
            try:
                self.pose_preview.reset(self._read_pose(pose))
            except _ERRORS as exc:
                # OSError.__str__ quotes Windows paths. Present a directly copyable filename.
                detail = f"{exc.strerror} · {exc.filename}" if isinstance(exc, OSError) and exc.filename else str(exc)
                self._message(detail, True)
        self._controls()

    def _state_controls(self):
        self.state.setEnabled(bool(self.entry and not self.entry.get("error")))
        changed = bool(self.state.isEnabled() and self.entry["status"] != self.state.currentData())
        self.apply_state.setEnabled(changed)
        needs_evidence = changed and self.state.currentData() == "verified"
        self.evidence.setEnabled(needs_evidence)
        if needs_evidence:
            self.evidence.setPlaceholderText(text("evidence"))

    def _apply_state(self):
        if not self.entry:
            return
        status = self.state.currentData()
        evidence = self.evidence.text().strip() if status == "verified" else ""
        if status == "verified" and not evidence:
            self.evidence.setFocus()
            self._message(text("evidence"), True)
            return
        asset_id = self.entry["id"]
        if not self._can_write(asset_id):
            return
        try:
            self.library.set_status(self.profile, self.kind, asset_id, status, evidence=evidence)
        except _ERRORS as exc:
            self._message(str(exc), True)
            return
        self._message(f"{text('updated')} · {asset_id} · {text(status)}")
        self.reload_library(asset_id)

    def _toggle_hunger(self):
        pose = self.poses.currentData()
        if self.kind != "pet_hungry" or not self.entry or not self.pet_use.isEnabled():
            return
        asset_id = self.entry["id"]
        digest = pose["sha256"] if pose else None
        if not self._can_write(asset_id):
            return
        selected = None if self.entry.get("active_sha256") == digest else digest
        try:
            self.library.set_active_pet_hunger(self.profile, asset_id, selected)
        except _ERRORS as exc:
            self._message(str(exc), True)
            return
        self.reload_library(asset_id)
        self._message(text("pet_changed"))

    def _open_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, text("file"), "", FILE_FILTER)
        if path:
            self._add_sources([Path(path)])

    def _open_folder(self):
        folder = W.QFileDialog.getExistingDirectory(self, text("folder"))
        if folder:
            self._add_sources(discover_sources([Path(folder)]))

    def _add_sources(self, paths):
        if not paths:
            self._message(text("no_media"), True)
            return
        self.external = list(dict.fromkeys([*paths, *self.external]))
        self.refresh_sources()

    def refresh_sources(self):
        paths = dict.fromkeys([*self.external, *discover_sources(self.roots)])
        with C.QSignalBlocker(self.sources):
            self.sources.clear()
            for i, path in enumerate(paths):
                self.sources.addItem(" / ".join(path.parts[-3:]), path)
                self.sources.setItemData(i, str(path), Qt.ItemDataRole.ToolTipRole)
            self.sources.setCurrentIndex(0 if paths else -1)
        self._open_source()

    def _open_source(self):
        if self.source:
            self.source.close()
            self.source = None
        path = self.sources.currentData()
        self.sources.setToolTip(str(path or ""))
        if path:
            try:
                self.source = MediaSource(path)
            except _ERRORS as exc:
                self._message(str(exc), True)
        count = self.source.count if self.source else 0
        for widget in (self.slider, self.position):
            with C.QSignalBlocker(widget):
                widget.setRange(1 if count else 0, count)
                widget.setValue(widget.minimum())
                widget.setEnabled(count > 1)
        self.position.setSuffix(f" / {count}")
        self._show_frame(self.position.value())

    def _show_frame(self, value):
        self.slider.setValue(value)
        self.prev.setEnabled(value > 1)
        self.next.setEnabled(value < self.position.maximum())
        self.frame = None
        self.frame_label.clear()
        if self.source:
            try:
                self.frame = self.source.read(value - 1)
                h, w = self.frame.shape[:2]
                self.frame_label.setText(f"{self.source.label(value - 1)}  ·  {w} × {h}")
                self._message()
            except _ERRORS as exc:
                self._message(str(exc), True)
        self.canvas.set_frame(self.frame)
        self.select_all.setEnabled(self.frame is not None)
        self._controls()

    def _full_crop(self):
        h, w = self.frame.shape[:2]
        self.canvas.box.setRect(0, 0, w, h)
        self._select_crop(0, 0, w, h)

    def _select_crop(self, x, y, w, h):
        if self.frame is None:
            return
        self.crop = bgra(self.frame[y:y+h, x:x+w])
        path = self.source.path
        label = self.source.label(self.position.value() - 1)
        source = "/".join(path.parts[-2:]) if path.name == label else f"{path.name}/{label}"
        self.provenance = f"{source} [{x},{y},{w},{h}]"
        self.canvas.hit.setRect(C.QRectF())
        self._message()
        self._remask()

    def _remask(self):
        mode = self.method.currentData()
        self.tolerance.setEnabled(mode == "edge")
        self.draft.reset(None)
        if self.crop is not None:
            try:
                if self.kind == "pet_hungry":
                    self.draft.reset(self.crop.copy())
                else:
                    self.draft.reset(cutout(self.crop, mode, self.tolerance.value()), self.crop[..., 3])
            except _ERRORS as exc:
                self._message(str(exc), True)
        self._edited()

    def _edited(self):
        self.canvas.hit.setRect(C.QRectF())
        self.undo.setEnabled(bool(self.draft.history))
        self._valid_hunger = False
        self.draft_label.clear()
        self.draft_label.setToolTip("")
        self.info.clear()
        if self.draft.sprite is not None:
            h, w = self.draft.sprite.shape[:2]
            self.draft_label.setText(f"{w} × {h}  ·  {self.provenance.split(' [')[0]}")
            self.draft_label.setToolTip(self.provenance)
            if self.kind == "pet_hungry":
                try:
                    hunger_crop(self.draft.sprite)
                except _ERRORS:
                    self._message(text("pet_invalid"), True)
                else:
                    self._valid_hunger = True
                    self._message()
            elif not np.any(self.draft.sprite[..., 3]):
                self._message(text("empty"), True)
            else:
                self._message()
        self._controls()

    def _match(self, preview):
        if self.frame is None or preview.sprite is None:
            return
        self.canvas.hit.setRect(C.QRectF())
        try:
            pet = self.kind == "pet_hungry"
            score, rect = (match_hunger if pet else best_match)(self.frame, preview.sprite)
        except _ERRORS as exc:
            self._message(str(exc), True)
            return
        self.canvas.hit.setRect(*rect)
        self._message(f"{text('match')} ({rect[0]}, {rect[1]})   {score:.1%}   ·   {text('pet_score' if pet else 'score')}")

    def _find_similar(self):
        query = thumbnail(self.draft.sprite)
        best = None
        for entry in self.visible_entries:
            for i, pose in enumerate(entry["poses"]):
                try:
                    ref = thumbnail(self._read_pose(pose))
                except _ERRORS:
                    continue
                score = max(similarity(query, ref), similarity(query, ref[:, ::-1]))
                if best is None or score > best[0]:
                    best = score, entry, i
        if best is None:
            self._message(text("empty_pose"), True)
            return
        score, entry, index = best
        self.assets.setCurrentRow(self.visible_entries.index(entry))
        self.poses.setCurrentIndex(index)
        self.info.setText(f"{text('near')}   {entry['name']}   {score:.1%}")
        self._message(f"{self.info.text()}   ·   {self.poses.currentText()}")

    def _append_mode(self, checked):
        self.name.setReadOnly(checked)
        self.asset_id.setReadOnly(checked)
        self.name.setText(self.entry["name"] if checked else "")
        self.asset_id.setText(self.entry["id"] if checked else "")
        if checked:
            inactive = self.entry["status"] in ("disabled", "excluded")
            warning = "recheck" if self.entry["status"] == "verified" else "pending"
            self._message(text("inactive" if inactive else warning), inactive or warning == "recheck")
        else:
            self._message()
        self._controls()

    def _controls(self):
        has_pose = self.pose_preview.sprite is not None
        has_cut = self.draft.sprite is not None and bool(np.any(self.draft.sprite[..., 3]))
        if self.kind == "pet_hungry":
            has_cut = self._valid_hunger
            pose = self.poses.currentData()
            active = bool(self.entry and self.entry.get("active_sha256") and
                          (not pose or self.entry["active_sha256"] == pose["sha256"]))
            verified = bool(has_pose and self.entry and self.entry["status"] == "verified")
            self.pet_use.setText(text("pet_clear" if active else "pet_use"))
            self.pet_use.setToolTip(text("pet_changed" if verified else "pet_review"))
            self.pet_use.setEnabled((verified or active) and not self.library_error)
        self.pose_match.setEnabled(has_pose and self.frame is not None)
        self.draft_match.setEnabled(has_cut and self.frame is not None)
        self.find.setEnabled(has_cut and bool(self.visible_entries))
        active = not self.append.isChecked() or (self.entry and self.entry["status"] in ("candidate", "verified"))
        self.save.setEnabled(bool(not self.library_error and has_cut and active
                                  and self.name.text().strip() and self.asset_id.text().strip()))

    def _save(self):
        asset_id = self.asset_id.text().strip()
        name = self.name.text().strip()
        existing = next((e for e in self.entries if e["id"] == asset_id), None)
        if existing and not self.append.isChecked():
            self._message(text("conflict"), True)
            return
        if existing and existing["status"] in ("disabled", "excluded"):
            self._message(text("inactive"), True)
            return
        if not self._can_write(asset_id):
            return
        old_count = len(existing["poses"]) if existing else 0
        try:
            png = (encode_hunger if self.kind == "pet_hungry" else encode_pose)(self.draft.sprite)
            saved = self.library.add_pose(self.profile, self.kind, asset_id, name, png,
                                          source=self.provenance, status="candidate")
        except _ERRORS as exc:
            self._message(str(exc), True)
            return
        duplicate = old_count == len(saved["poses"])
        self.append.setChecked(False)
        with C.QSignalBlocker(self.search), C.QSignalBlocker(self.state_filter):
            self.search.clear()
            self.state_filter.setCurrentIndex(0)
        self._message(f"{text('duplicate' if duplicate else 'saved')}   ·   {asset_id}", bool(duplicate))
        self.reload_library(saved["id"])
        if self.entry and self.entry["id"] == saved["id"]:
            self.poses.setCurrentIndex(self.poses.count() - 1)

    def showEvent(self, event):
        super().showEvent(event)
        if self.source is None and self.sources.currentData() is not None:
            self._open_source()

    def closeEvent(self, event):
        if self.source:
            self.source.close()
            self.source = None
        super().closeEvent(event)
