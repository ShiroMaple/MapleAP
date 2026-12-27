"""Desktop tools that never capture the game, focus a window or emit input."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.core.asset_pack import check_installation
from src.core.character_registry import character_draft
from src.core.config import config
from src.core.game_profiles import calibration_id, game_version
from src.core.i18n import tr
from src.core.paths import get_assets_root, get_runtime_root
from src.gui.hotkey_button import HotkeyButton
from src.gui.patrol_preferences import PatrolPreferences
from src.gui.qt_compat import Qt, QtCore, QtWidgets as W, QPixmap, QImage
from src.gui.theme import make_ui_font


def label(name, **kwargs):
    return tr("patrol_ui." + name, **kwargs)


class DesktopTools:
    def build_tools(self, bar):
        self._cn = self.profile == "classic_cn"
        self._offline = False
        self._offline_path = None
        self._manager = None
        self._sampling = False
        self._read_error = self._asset_error = ""
        self._asset_id = None
        self._prefs = None
        self._draft = self._last_read = None
        self.profile_box = W.QComboBox()
        self.profile_box.addItem("MSCW", "mscw_classic")
        self.profile_box.addItem(label("client_cn"), "classic_cn")
        self.layout_box = W.QComboBox()
        self.layout_box.addItem("Classic", "mscw_classic")
        self.layout_box.addItem("Modern", "mscw_modern")
        if self._cn:
            self.layout_box.hide()
        self.reset_selectors()
        self.profile_box.activated.connect(self._switch)
        self.layout_box.activated.connect(self._switch_layout)
        self.templates = W.QPushButton()
        self.templates.clicked.connect(self.open_manager)
        self.sample_player = W.QPushButton()
        self.sample_player.clicked.connect(self.open_samples)
        self.sample_player.setVisible(not self._cn)
        self.tools = W.QPushButton()
        self.menu = W.QMenu(self.tools)
        self.tools.setMenu(self.menu)
        self.actions_menu = {}
        for name, handler in (("checks", self.show_checks), ("offline_open", self.open_image),
                              ("offline_save", self.save_frame), ("sample_player", self.open_samples),
                              ("draft", self.edit_draft),
                              ("reset_ui", self.restore_settings)):
            if name == "sample_player" and self._cn:
                continue
            if name == "reset_ui":
                self.menu.addSeparator()
            action = self.menu.addAction(label(name))
            action.triggered.connect(handler)
            self.actions_menu[name] = action
        self.menu.aboutToShow.connect(self._menu_state)
        for btn in (self.templates, self.sample_player, self.tools, self.profile_box, self.layout_box):
            if btn is self.profile_box:
                bar.addStretch(1)
            btn.setMinimumHeight(34)
            bar.addWidget(btn)

    def reset_selectors(self):
        self.profile_box.setCurrentIndex(self.profile_box.findData(calibration_id(self.profile)))
        self.layout_box.setCurrentIndex(self.layout_box.findData(self.profile))

    def _switch_layout(self):
        if not self._cn and self.layout_box.isEnabled():
            self._request_profile(self.layout_box.currentData())

    def _menu_state(self):
        idle = self.profile_box.isEnabled()
        if not self._cn:
            self.actions_menu["sample_player"].setEnabled(self.sample_player.isEnabled())
        for key, enabled in (("offline_save", self._picture is not None),
                             ("offline_open", idle and not self._monitor),
                             ("draft", idle and bool(self._identity and self._identity.job
                                                    and self._identity.name and not self._identity.matched)),
                             ("reset_ui", idle and self._available and not self._cn)):
            self.actions_menu[key].setEnabled(enabled)

    def translate_tools(self):
        self.profile_box.setItemText(1, label("client_cn"))
        self.profile_box.setToolTip(label("client_game"))
        self.layout_box.setToolTip(label("layout_mode"))
        self.templates.setText(label("manager"))
        self.sample_player.setText(label("sample_short"))
        self.sample_player.setToolTip(label("sample_player"))
        self.tools.setText(label("tools"))
        for key, action in self.actions_menu.items():
            action.setText(label(key))

    def _sample_frame(self):
        """Read the original idle preview, never the resized widget or a worker overlay."""
        if (self._picture_from_worker or self._locked or self._closing
                or not (self._monitor or self._offline) or self._picture is None):
            return None
        import numpy as np
        image = self._picture.toImage().convertToFormat(QImage.Format.Format_BGR888)
        data = image.constBits()
        if hasattr(data, "setsize"):
            data.setsize(image.sizeInBytes())
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        return pixels[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()

    def open_samples(self):
        if self._cn or not self.sample_player.isEnabled() or self._manager or self._sampling:
            return
        from src.gui.player_samples import PlayerSampleDialog
        self._sampling = True
        if self._entry:
            self._entry.cancel()
        self._preview_scanning = False
        try:
            dialog = PlayerSampleDialog(self, config.profile_data(self.profile),
                                        self.panel.preset_characters, self._sample_frame, self.appearance.theme,
                                        character=self._identity.character if self._identity else None)
            saved = dialog.exec()
            dialog.deleteLater()
        finally:
            self._sampling = False
            self._preview_scan_due = 0.
        if saved and not self._closing and not self._locked:
            self._log(label("sample_saved"))
            self._problem = self.reason = ""
            self.state = "ready"
            if not self._offline:
                self._identity = self._target = None
                self.panel.set_identity(None)
            self._sync()
            # Imported samples never grant permission. Only a new scan can bind.
            if self._entry and not self._offline and not self._monitor:
                self._initial_identity()

    def open_manager(self):
        if not self.profile_box.isEnabled():
            return
        from src.gui.template_manager import TemplateManagerWindow
        if self._manager is None:
            self._manager = TemplateManagerWindow(game_version(self.profile), self)
            self._manager.setWindowModality(Qt.WindowModality.WindowModal)
            self._manager.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self._manager.destroyed.connect(self._manager_closed)
        self._manager.show()
        self._manager.raise_()

    def _manager_closed(self):
        self._manager = None

    def check_assets(self):
        self._asset_error = ""
        try:
            self._asset_id = check_installation()
        except (ValueError, OSError, TypeError) as exc:
            self._asset_id = None
            self._asset_error = f"{label('assets_missing')}\n{exc}"
        return not self._asset_error

    def show_checks(self):
        self.check_assets()
        if self._cn:
            self._sync()
        try:
            root = get_assets_root()
        except ValueError:
            root = "—"
        version = self.profile_box.currentText()
        if not self._cn:
            version += " · " + self.layout_box.currentText()
        msg = [version, self.dashboard.identity.text(), self._read_error]
        msg += [label("assets_ok") + "  ·  " + (self._asset_error or
                (label("assets_source") if self._asset_id == "source" else self._asset_id)), root]
        if not self._cn and self._available:
            try:
                self.panel.arguments()
                problem = self.panel._key_errors.get(self.panel._active_job().job)
            except (ValueError, OSError) as exc:
                problem = str(exc)
            msg.append(label("key_check") + "  ·  " + (problem or label("check_pass")))
            msg.append(label("check_next"))
        elif self._cn:
            msg.append(self.classic.status.text())
            try:
                self.classic._validate_ui_guards()
                if self.classic.current_combat_mode() == "target" and not self._asset_error:
                    from tools.classic_session import classic_probe
                    probe = classic_probe(config.profile_data(self.profile),
                                          candidates=self.classic.include_candidates.isChecked())
                    msg.append(label("cn_coverage", species=len({p[0] for p in probe.poses}),
                                     poses=len(probe.poses)))
            except (OSError, ValueError) as exc:
                msg.append(str(exc))
        else:
            msg.append(self.spec_error())
        if self._entry:
            msg.append(self._entry.key_error)
        if self._prefs:
            msg += self._prefs.last_warnings
        W.QMessageBox.information(self, label("checks"), "\n".join(filter(None, msg)))

    def spec_error(self):
        return self.panel._spec.error or next((j.error for j in self.panel._spec.jobs if j.error), "")

    def init_settings(self):
        if not self._remember:
            return
        state = QtCore.QSettings().value("patrol/geometry")
        if isinstance(state, QtCore.QByteArray):
            self.restoreGeometry(state)
        if not self._cn and self._available:
            self._prefs = PatrolPreferences(self.panel)
            self._prefs.restore()
            for issue in self._prefs.last_warnings:
                self._log(issue)

    def save_settings(self):
        if self._remember:
            QtCore.QSettings().setValue("patrol/geometry", self.appearance.save_geometry())
        if self._prefs and not self._prefs.flush():
            self._log("\n".join(self._prefs.last_warnings))

    def restore_settings(self):
        if self._cn or not self.profile_box.isEnabled():
            return
        if W.QMessageBox.question(self, label("reset_ui"), label("reset_ask")) == W.QMessageBox.StandardButton.Yes:
            if self._prefs:
                if not self._prefs.reset():
                    W.QMessageBox.warning(self, label("reset_ui"), "\n".join(self._prefs.last_warnings))
            else:
                self.panel.reset_preferences()
            self._sync()

    def open_image(self):
        path, _ = W.QFileDialog.getOpenFileName(self, label("offline_open"), "", "PNG / JPEG (*.png *.jpg *.jpeg)")
        if path:
            try:
                self.inspect_image(path)
            except (OSError, ValueError, RuntimeError) as exc:
                W.QMessageBox.warning(self, label("offline_open"), str(exc))

    def inspect_image(self, path):
        import cv2
        import numpy as np
        from src.vision.player_identity import identify_player
        if self._monitor or not self.profile_box.isEnabled():
            raise RuntimeError(label("standby"))
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if Path(path).stat().st_size else None
        profile = config.profile_data(self.profile)
        size = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
        native = profile["vision"]["player_identity"].get("native_window_size")
        if image is None or list(image.shape[1::-1]) not in (size, native):
            raise ValueError(label("image_invalid"))
        if self._entry:
            self._entry.cancel()
        self._preview_scanning = False
        self._identity = identify_player(image, profile, ())
        if not self._cn:
            self.panel.set_identity(None)
        self._offline = True
        self._offline_path = str(Path(path).resolve())
        if self._cn:
            self.classic.clear_result()
        self._draft = self._last_read = None
        self._read_error = "" if self._identity else label("identity_missing")
        h, w = image.shape[:2]
        self._picture = QPixmap.fromImage(QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888))
        self._picture_from_worker = False
        self.dashboard.tabs.setCurrentIndex(0)
        self._paint_preview()
        self._sync()

    def save_frame(self):
        if self._picture is None:
            return
        folder = Path(get_runtime_root()) / "screenshots" / game_version(self.profile)
        try:
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png")
            if not self._picture.save(str(path), "PNG"):
                raise OSError(str(path))
            self._log(str(path))
            self.statusBar().showMessage(str(path), 4500)
        except OSError as exc:
            W.QMessageBox.warning(self, label("offline_save"), str(exc))

    def track_character(self, identity):
        last, self._last_read = self._last_read, None
        self._draft = None
        if not identity or identity.matched or not identity.job or not identity.name:
            return
        self._last_read = (identity.job, identity.name)
        if self._remember and last == self._last_read:
            try:
                self._draft = character_draft(self.profile, identity, config.profile_data(self.profile))
            except (OSError, ValueError) as exc:
                self._log(str(exc))

    def edit_draft(self):
        who = self._identity
        if not self.profile_box.isEnabled() or not who or who.matched:
            return
        profile = config.profile_data(self.profile)
        try:
            draft = character_draft(self.profile, who, profile)
            if draft is None:
                return
            form = W.QDialog(self)
            form.setWindowTitle(label("draft"))
            layout = W.QFormLayout(form)
            layout.addRow(W.QLabel(f"{who.job_text}   ·   {who.name}"))
            buttons = {}
            for key in ("attack", "jump", "potion_hp", "potion_mp"):
                button = HotkeyButton(key, draft.get(key, ""), form)
                buttons[key] = button
                layout.addRow(label("draft_" + key), button)
            layout.addRow(W.QLabel(label("draft_msg")))
            actions = W.QDialogButtonBox
            box = actions(actions.StandardButton.Save | actions.StandardButton.Cancel)
            box.accepted.connect(form.accept)
            box.rejected.connect(form.reject)
            layout.addRow(box)
            while form.exec():
                try:
                    character_draft(self.profile, who, profile,
                                    bindings={k:b.key_name for k,b in buttons.items() if b.key_name})
                    self.statusBar().showMessage(label("settings_saved"), 3500)
                    break
                except ValueError as exc:
                    W.QMessageBox.warning(self, label("draft"), str(exc))
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(self, label("draft"), str(exc))

    def build_client_controls(self):
        """Supply client-specific fields to the single visible PatrolPanel."""
        self.hud_fields = {}
        if not self._cn:
            return None
        from src.gui.classic_panel import ClassicPanel

        self.hud_fields = {key: self.actions_menu[key] for key in ("offline_open", "offline_save", "checks")}
        self.draft_button = self.actions_menu["draft"]
        controls = ClassicPanel(self)
        controls.seconds.valueChanged.connect(self._refresh_classic_time)
        return controls

    def _refresh_classic_time(self):
        self.dashboard.clock.setText(self.classic.seconds.text() if self.classic.seconds.value()
                                     else label("unlimited"))

    def sync_hud(self):
        d, who = self.dashboard, self._identity
        if self._offline:
            d.tabs.setTabText(0, label("offline_tag"))
        if not self._cn:
            if self._asset_error:
                d.note.setText(label("assets_missing"))
                d.note.setToolTip(self._asset_error)
            return
        hud = getattr(who, "hud", None) or {}
        if self._offline or not self._available:
            d.caption.setText(label("hud_read"))
        self._refresh_classic_time()
        d.detail.setText(self._read_error or label("no_jobs"))
        if who:
            d.decision.setText(who.name or label("identity_missing"))
            d.detail.setText("   ·   ".join(filter(None, (who.job_text,
                             f"Lv. {hud['level']}" if hud.get("level") else ""))))
            d.note.setText(label("hud_status"))
            d.note.setToolTip(d.note.text())
        for header, content, key, text in (
            (d.feedback_title, d.feedback, "hud_map", hud.get("map_name")),
            (d.target_title, d.target, "hud_marker", hud.get("marker")),
            (d.recent_title, d.recent, "client_game", self.profile_box.currentText()),
        ):
            header.setText(label(key))
            content.setText(str(text or "—"))
            content.setToolTip(content.text())
        self._paint_vitals(hud.get("hp"), hud.get("mp"))
        for key, gauge in (("hp", d.hp), ("mp", d.mp)):
            if hud.get(key + "_max") and hud.get(key + "_now") is not None:
                gauge.setFormat(f"{key.upper()}   {hud[key + '_now']} / {hud[key + '_max']}")
        self.draft_button.setText(label("draft"))
        self.draft_button.setEnabled(bool(who and who.job and who.name and not who.matched))
        for key, button in self.hud_fields.items():
            button.setText(label(key))
        self.hud_fields["offline_open"].setEnabled(not self._monitor)
        self.hud_fields["offline_save"].setEnabled(self._picture is not None)
        self.classic.sync()
