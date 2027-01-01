"""Desktop tools using the shared read-only preview, without focus changes or input."""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path

from src.core.asset_pack import check_installation
from src.core.character_registry import character_draft
from src.core.config import config
from src.core.game_profiles import calibration_id, game_version
from src.earnings import HUD_SELECTIONS
from src.core.i18n import i18n, tr
from src.core.paths import get_assets_root, get_runtime_root
from src.gui.hotkey_button import HotkeyButton
from src.gui.patrol_preferences import PatrolPreferences
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W, QPixmap, QImage
from src.gui.theme import make_ui_font


def label(name, **kwargs):
    return tr("patrol_ui." + name, **kwargs)


class DesktopTools:
    def build_tools(self, bar):
        self._cn = self.profile == "classic_cn"
        self._offline = False
        self._offline_path = None
        self._manager = None
        self._map_dialog = None
        self._sampling = False
        self._read_error = self._asset_error = ""
        self._asset_id = None
        self._prefs = None
        self._draft = self._last_read = None
        self.profile_box = W.QComboBox()
        self.profile_box.addItem("MSCW", "mscw_classic")
        self.profile_box.addItem(label("client_cn"), "classic_cn")
        self.client_languages = {}
        for index in range(self.profile_box.count()):
            client = self.profile_box.itemData(index)
            try:
                language = config.profile_data(client).get("game_language")
            except (ValueError, OSError):
                language = None
            self.client_languages[client] = i18n.SUPPORTED_LANGUAGES.get(language)
        self.layout_box = W.QComboBox()
        self.layout_box.addItem("Classic", "classic" if self._cn else "mscw_classic")
        self.layout_box.addItem("Modern", "modern" if self._cn else "mscw_modern")
        self.reset_selectors()
        self.profile_box.activated.connect(self._switch)
        self.layout_box.activated.connect(self._switch_layout)
        self.templates = W.QPushButton()
        self.templates.clicked.connect(self.open_manager)
        self.sample_player = W.QPushButton()
        self.sample_player.clicked.connect(self.open_samples)
        self.tools = W.QPushButton()
        self.menu = W.QMenu(self.tools)
        self.tools.setMenu(self.menu)
        from src.core.map_survey import MapSurvey
        try:
            map_profile = config.profile_data(self.profile)
        except (ValueError, OSError):
            map_profile = {"profile_name": self.profile}
        enabled = not self._remember or QtCore.QSettings().value("patrol/collect_maps", True, type=bool)
        self.map_survey = MapSurvey(map_profile, enabled=enabled, on_toggle=self._map_toggle)
        self.maps_action = self.menu.addAction("")
        self.maps_action.triggered.connect(self.open_map_manager)
        self.collect_maps = self.menu.addAction("")
        self.collect_maps.setCheckable(True)
        self.collect_maps.setChecked(self.map_survey.enabled)
        self.collect_maps.toggled.connect(self.map_survey.set_enabled)
        self.collect_maps.setEnabled(self.map_survey.available)
        self.maps_action.setEnabled(self.map_survey.available)
        if self._live_maps and self.map_survey.available:
            self.transport.map_profile = self.profile
            self.transport.map_enabled = self.map_survey.enabled
        self.menu.addSeparator()
        self.actions_menu = {}
        for name, handler in (("checks", self.show_checks), ("offline_open", self.open_image),
                              ("offline_save", self.save_frame),
                              ("draft", self.edit_draft),
                              ("reset_ui", self.restore_settings)):
            if name == "reset_ui":
                self.menu.addSeparator()
            action = self.menu.addAction(label(name))
            action.triggered.connect(handler)
            self.actions_menu[name] = action
        from src.gui.patrol_efficiency import text
        self.menu.addSeparator()
        self.record_rates = self.menu.addAction(text("track"))
        self.record_rates.setCheckable(True)
        enabled = (not self._remember or QtCore.QSettings().value("patrol/efficiency", True, type=bool))
        self.record_rates.setChecked(enabled and os.environ.get("MAPLEAP_EFFICIENCY") != "0")
        self.record_rates.toggled.connect(self._set_tracking)
        self.rate_history = self.menu.addAction(text("history"))
        self.rate_history.triggered.connect(self.open_efficiency)
        self.wallet_action = self.menu.addAction("")
        self.wallet_action.setVisible(self.profile in HUD_SELECTIONS)
        self.wallet_action.triggered.connect(self.open_wallet)
        from src.core.patrol_performance import preset
        current = QtCore.QSettings().value("patrol/performance") if self._remember else None
        self.performance_preset = preset(current).name
        self.menu.addSeparator()
        self.performance_action = self.menu.addAction("")
        self.performance_action.triggered.connect(self.open_performance)
        self.archive_action = self.menu.addAction("")
        self.archive_action.triggered.connect(self.open_archive)
        self.menu.addSeparator()
        for name in ("record_incidents", "show_evidence"):
            action = self.menu.addAction(label(name))
            self.actions_menu[name] = action
            action.setCheckable(True)
            if self._remember:
                action.setChecked(QtCore.QSettings().value("patrol/"+name, False, type=bool))
            action.toggled.connect(lambda enabled, key=name: self._review_option(key, enabled))
        self.menu.addSeparator()
        self.actions_menu["open_review"] = self.menu.addAction(label("open_review"))
        self.actions_menu["open_review"].triggered.connect(self.open_review)
        self.view_menu = self.menu.addMenu("")
        self.view_group = QtGui.QActionGroup(self.view_menu)
        self.view_actions = {}
        self._view_token = None
        self._view_timer = QtCore.QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.timeout.connect(self._stop_view)
        for choice in ("off", "minimap", "game"):
            option = self.view_menu.addAction("")
            option.setCheckable(True)
            self.view_group.addAction(option)
            option.triggered.connect(lambda checked, value=choice: self._share_view(value))
            self.view_actions[choice] = option
        self.view_actions["off"].setChecked(True)
        self.view_menu.setEnabled(os.getenv("MAPLEAP_TELEMETRY") != "0")
        self.capture_menu = self.menu.addMenu("")
        self.actions_menu["about"] = self.menu.addAction(label("about"))
        self.actions_menu["about"].triggered.connect(self.show_about)
        self.menu.aboutToShow.connect(self._menu_state)
        for btn in (self.templates, self.sample_player, self.tools, self.profile_box, self.layout_box):
            if btn is self.profile_box:
                bar.addStretch(1)
            btn.setMinimumHeight(34)
            bar.addWidget(btn)

    def reset_selectors(self):
        self.profile_box.setCurrentIndex(self.profile_box.findData(calibration_id(self.profile)))
        selected = self.profile
        if self._cn:
            selected = self.classic.layout_name if getattr(self, "classic", None) else "classic"
        self.layout_box.setCurrentIndex(self.layout_box.findData(selected))

    def _switch_layout(self):
        if not self.layout_box.isEnabled() or self._manager or self._sampling:
            self.reset_selectors()
            return
        layout = self.layout_box.currentData()
        if not self._cn:
            self._request_profile(layout)
            return
        try:
            self.classic.change_layout(layout)
            if self._remember:
                QtCore.QSettings().setValue("patrol/classic_cn/layout", layout)
        except (OSError, ValueError) as exc:
            self._log(str(exc))
        self.reset_selectors()
        self._sync()

    def _menu_state(self):
        idle = self.profile_box.isEnabled()
        self.performance_action.setEnabled(self._maintenance_ready())
        self.archive_action.setEnabled(self._maintenance_ready())
        self.wallet_action.setEnabled(idle)
        self.rate_history.setEnabled(self.dashboard.efficiency.open_history.isEnabled())
        self.record_rates.setEnabled(idle and os.environ.get("MAPLEAP_EFFICIENCY") != "0")
        self.actions_menu["record_incidents"].setEnabled(idle)
        self.actions_menu["open_review"].setEnabled(self.dashboard.review.isEnabled())
        for key, enabled in (("offline_save", self._picture is not None),
                             ("offline_open", idle and not self._monitor),
                             ("draft", idle and bool(self._identity and self._identity.job
                                                    and self._identity.name and not self._identity.matched)),
                             ("reset_ui", idle and self._available)):
            self.actions_menu[key].setEnabled(enabled)

    def translate_tools(self):
        from src.gui.patrol_efficiency import text
        from src.gui.patrol_wallet_dialog import label as wallet_label
        from src.gui.patrol_archive_dialog import label as archive_label
        self._show_performance()
        self.archive_action.setText(archive_label("title"))
        self.wallet_action.setText(wallet_label("title"))
        self.rate_history.setText(text("history"))
        self.record_rates.setText(text("track"))
        self.dashboard.tabs.setTabText(2, text("title"))
        self.dashboard.efficiency.refresh()
        for index, client in enumerate(("MSCW", label("client_cn"))):
            language = self.client_languages.get(self.profile_box.itemData(index))
            self.profile_box.setItemText(index, f"{client} · {language or '—'}")
        self.profile_box.setAccessibleName(label("client_game"))
        self.profile_box.setToolTip(label("game_language_hint"))
        self.capture_menu.setTitle(label("capture_key"))
        self.capture_actions[""].setText(label("no_shortcut"))
        self.layout_box.setToolTip(label("layout_mode"))
        self.templates.setText(label("manager"))
        self.sample_player.setText(label("sample_short"))
        self.sample_player.setToolTip(label("sample_player"))
        self._view_labels()
        self.maps_action.setText(label("manage_maps"))
        self.collect_maps.setText(label("collect_maps"))
        if self._map_dialog is not None:
            self._map_dialog.retranslate_ui()
        for key, action in self.actions_menu.items():
            action.setText(label(key))

    def _view_labels(self):
        self.view_menu.setTitle(label("mcp_view"))
        for key, action in self.view_actions.items():
            action.setText(label("mcp_view_" + key))
        self.tools.setText(label("tools") + (" · MCP" if self._view_token else ""))

    def _stop_view(self):
        if self._view_token is None:
            return
        from src.core import game_view
        from src.telemetry import view
        self._view_timer.stop()
        token, self._view_token = self._view_token, None
        if token:
            game_view.set_view(None, self.profile)
            if hasattr(self.transport, "set_view"):
                self.transport.set_view(None)
            try:
                view.revoke(self._view_folder, token)
            except (OSError, ValueError):
                self._log(label("mcp_view_error"))
        self.view_actions["off"].setChecked(True)
        self._view_labels()

    def _share_view(self, region):
        from src.core import game_view
        from src.telemetry import storage, view
        self._stop_view()
        if region == "off" or self._closing:
            return
        try:
            self._view_folder = storage.observation_dir()
            self._view_token = view.approve(self._view_folder, self.profile, region)
            game_view.set_view(self._view_token, self.profile)
            if hasattr(self.transport, "set_view"):
                self.transport.set_view(self._view_token)
            self._view_timer.start(view.GRANT_SECONDS * 1000)
            self.view_actions[region].setChecked(True)
            self._view_labels()
            self.statusBar().showMessage(label("mcp_view_hint"), 7000)
        except (OSError, RuntimeError, ValueError):
            self._stop_view()
            self.view_actions["off"].setChecked(True)
            self.statusBar().showMessage(label("mcp_view_error"), 7000)

    def _map_toggle(self, enabled):
        with QtCore.QSignalBlocker(self.collect_maps):
            self.collect_maps.setChecked(enabled)
        if self._remember:
            QtCore.QSettings().setValue("patrol/collect_maps", enabled)
        if self._live_maps and hasattr(self.transport, "set_mapping"):
            self.transport.set_mapping(enabled)
        if self._map_dialog is not None:
            self._map_dialog.refresh()

    def open_map_manager(self):
        if self._closing or not self.map_survey.available:
            return
        from src.gui.map_manager import MapManagerDialog
        if self._map_dialog is None:
            self._map_dialog = MapManagerDialog(self, self.map_survey, self.appearance.theme)
            self._map_dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self._map_dialog.destroyed.connect(self._map_manager_closed)
        self._map_dialog.show()
        self._map_dialog.raise_()

    def _map_manager_closed(self):
        self._map_dialog = None

    def setup_capture_keys(self):
        from src.gui.patrol_entry import capture_keys
        profile = self.classic.profile_data if self._cn else config.raw
        reserved = getattr(getattr(self._entry, "keys", None), "keys", ())
        if not isinstance(reserved, (tuple, list, frozenset, set)):
            reserved = ()
        self.capture_choices = {key: vk for key, vk in capture_keys(profile).items() if vk not in reserved}
        self.capture_actions = {}
        group = QtGui.QActionGroup(self.capture_menu)
        group.setExclusive(True)
        for key in (*self.capture_choices, ""):
            action = self.capture_menu.addAction(key.upper())
            action.setCheckable(True)
            action.triggered.connect(lambda _, k=key: self._set_capture_key(k))
            self.capture_actions[key] = action
            group.addAction(action)
        self.capture_menu.setEnabled(bool(self.capture_choices and self._hotkeys))
        self._capture_pref = "patrol/capture_key/" + self.profile
        default = next(iter(self.capture_choices), "")
        saved = QtCore.QSettings().value(self._capture_pref, default) if self._remember else default
        saved = saved.strip().lower() if isinstance(saved, str) else default
        self._set_capture_key(saved if saved in self.capture_actions else default, initial=True)

    def _set_capture_key(self, key, *, initial=False):
        self.capture_actions[key].setChecked(True)
        keys = getattr(self._entry, "keys", None)
        if keys is not None:
            keys.set_capture(self.capture_choices.get(key, 0))
        self.capture_key = key.upper() if self._hotkeys else ""
        if not initial:
            if self._remember:
                QtCore.QSettings().setValue(self._capture_pref, key)
            self._sync()

    def show_about(self):
        from src.version import __version__
        dialog = W.QDialog(self)
        dialog.setWindowTitle(label("about"))
        layout = W.QVBoxLayout(dialog)
        layout.setContentsMargins(26, 24, 26, 20)
        layout.setSpacing(12)
        title = W.QLabel(f"MapleAP   ·   V{__version__}")
        title.setFont(make_ui_font(pixel_size=20, bold=True))
        layout.addWidget(title)
        layout.addWidget(W.QLabel(label("author") + "   ShiroMaple"))
        url = "https://github.com/ShiroMaple/MapleAP"
        link = W.QLabel(f'<a href="{url}">{url}</a>')
        link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        link.setOpenExternalLinks(True)
        layout.addWidget(link)
        layout.addWidget(W.QLabel("© 2026 ShiroMaple"))
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()

    def _review_option(self, name, enabled):
        if self._remember:
            QtCore.QSettings().setValue("patrol/"+name, enabled)
        if name == "show_evidence":
            self.dashboard.layers.setChecked(enabled)
            self._live_view = None
            self.dashboard.preview.evidence = None
            self.dashboard.preview.update()
            request = getattr(self.transport, "review", None)
            if request and self.transport.busy and self._active_mode in ("auto", "manual") and not self._annotation:
                request("evidence_on" if enabled else "evidence_off")

    def bind_review_controls(self):
        from src.gui.patrol_preview_meter import PreviewMeter
        self._recording_clips = False
        self._live_view = None
        d = self.dashboard
        self.preview_meter = PreviewMeter(self)
        d.efficiency.history_requested.connect(self.open_efficiency)
        self.transport.performance_preset = self.performance_preset
        self._set_tracking(self.record_rates.isChecked(), initial=True)
        d.mark.hide()
        d.review.clicked.connect(self.open_review)
        from src.gui.patrol_evidence import install_live_layers
        install_live_layers(d.layers, d.preview)
        toggle = self.actions_menu["show_evidence"]
        d.layers.setChecked(toggle.isChecked())
        d.layers.toggled.connect(toggle.setChecked)
        d.mark.clicked.connect(self.mark_clip)

    def _set_tracking(self, value, *, initial=False):
        if self._remember and not initial and os.environ.get("MAPLEAP_EFFICIENCY") != "0":
            QtCore.QSettings().setValue("patrol/efficiency", value)
        self.transport.track_efficiency = value
        card = self.dashboard.efficiency
        was_active = self.preview_meter.session is not None
        self.preview_meter.sync()
        card.tracking = value
        if not value:
            card.present(None)
            if was_active:
                self._sync()
        else:
            card.refresh()

    def open_efficiency(self):
        if self.transport.busy or self._locked or self._closing:
            return
        from src.gui.patrol_efficiency_history import HistoryDialog
        dialog = HistoryDialog(self, self.profile)
        dialog.exec()
        dialog.deleteLater()

    def open_wallet(self):
        if (self.transport.busy or self._locked or self._closing or not self.profile_box.isEnabled()
                or self.profile not in HUD_SELECTIONS):
            return
        from src.gui.patrol_wallet_dialog import WalletCalibrationDialog
        dialog = WalletCalibrationDialog(self._tool_profile(), parent=self)
        dialog.exec()
        dialog.deleteLater()

    def _maintenance_ready(self):
        return (self.profile_box.isEnabled() and not self.transport.busy and not self._locked
                and not self._closing and not self._manager and not self._sampling
                and not self._scan_mode and self.plan is None and not self._annotation)

    def _show_performance(self):
        from src.gui.patrol_performance_dialog import label as perf
        self.performance_action.setText(perf("title")+"   ·   "+perf(self.performance_preset))

    def _show_maintenance(self, dialog):
        """Pause any idle preview during offline work. Never arm a worker here."""
        resume = self._monitor and self.source is not None
        self._stop_capture_only()
        try:
            return dialog.exec()
        finally:
            if (resume and not getattr(dialog, "changed", False) and self._monitor
                    and self._maintenance_ready()):
                self._start_preview()
            dialog.deleteLater()

    def open_performance(self):
        if not self._maintenance_ready():
            return
        from src.core.patrol_performance import preset
        from src.gui.patrol_performance_dialog import PerformanceDialog
        dialog = PerformanceDialog(self, self.performance_preset, self.output)
        if self._show_maintenance(dialog) == W.QDialog.DialogCode.Accepted:
            self.performance_preset = preset(dialog.selected).name
            self.transport.performance_preset = self.performance_preset
            if self._remember:
                QtCore.QSettings().setValue("patrol/performance", self.performance_preset)
            self._show_performance()
            self._log(self.performance_action.text())

    def open_archive(self):
        if not self._maintenance_ready():
            return
        from src.gui.patrol_archive_dialog import ArchiveDialog
        if self._prefs and not self._prefs.flush():
            W.QMessageBox.warning(self, self.archive_action.text(), "\n".join(self._prefs.last_warnings))
            return
        dialog = ArchiveDialog(self, Path(get_runtime_root()))
        self._show_maintenance(dialog)
        if dialog.changed:
            # The import dialog already confirmed the restart. Neither closing
            # the old controls nor a delayed preference save may undo it.
            if self._prefs:
                self._prefs.detach_after_import()
                self.panel.preferences = self._prefs = None
            self._remember = False
            self.appearance.path = None
            self.close()

    def mark_clip(self):
        request = getattr(self.transport, "review", None)
        if not (request and self._recording_clips and request("review_mark")):
            self._log(label("mark_failed"))

    def open_review(self):
        if not self.dashboard.review.isEnabled() or self.transport.busy or self._locked or self._closing:
            return
        from src.gui.patrol_review import ReviewDialog
        dialog = ReviewDialog(self, self.output)
        dialog.exec()
        dialog.deleteLater()

    def _review_args(self, args):
        args = list(args)
        self._recording_clips = (self.actions_menu["record_incidents"].isChecked()
                                 and "--no-tail" not in args and "final_only" not in args)
        if self._recording_clips:
            args.append("--incident-clips")
        elif self.actions_menu["record_incidents"].isChecked():
            self._log(label("no_extra_recording"))
        if self.actions_menu["show_evidence"].isChecked():
            args.append("--show-evidence")
        return args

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
        if not self.sample_player.isEnabled() or self._manager or self._sampling:
            return
        from src.gui.player_samples import PlayerSampleDialog
        self._sampling = True
        if self._entry:
            self._entry.cancel()
        self._preview_scanning = False
        temporary = None
        initial_seq = None

        def start_capture():
            nonlocal temporary, initial_seq
            if (self._closing or self._locked or self.transport.busy
                    or self._global_stopping or not self._sampling):
                return False
            if not self._monitor:
                from src.core.context import context
                initial_seq = context.latest_frame_seq
                self._toggle_preview()
                temporary = self.source
            return self._monitor and self.source is not None

        def current_frame():
            # A just-started source must deliver its own first frame. Ignore
            # cached pixels from a previous session, including a worker preview.
            if self._offline or (temporary is not None and (
                    self.source is not temporary or self._seq <= initial_seq)):
                return None
            return self._sample_frame()

        try:
            dialog = PlayerSampleDialog(self, config.profile_data(self.profile),
                                        {} if self._cn else self.panel.sample_characters(), self._sample_frame, self.appearance.theme,
                                        character=getattr(self._identity, "character", None))
            dialog.current_frame = current_frame
            dialog.start_capture = start_capture
            saved = dialog.exec()
            dialog.deleteLater()
        finally:
            self._sampling = False
            if temporary is not None and self.source is temporary and self._monitor:
                self._toggle_preview()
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

    def open_pet_templates(self):
        if self.templates.isEnabled():
            self.open_manager()
            if self._manager is not None:
                self._manager.select_category("pet_hungry", profile=game_version(self.profile))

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
        if not self._closing:
            self.panel.refresh_pet_sources()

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
        version = self.profile_box.currentText() + " · " + self.layout_box.currentText()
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
        if not self.panel._spec.error:
            self._prefs = PatrolPreferences(self.panel)
            self.panel.preferences = self._prefs
            self._prefs.restore()
            if self._cn:
                self._prefs.import_classic_legacy(self.classic)
                if QtCore.QSettings().value("patrol/classic_cn/layout") == "modern":
                    self.layout_box.setCurrentIndex(self.layout_box.findData("modern"))
                    self._switch_layout()
            for issue in self._prefs.last_warnings:
                self._log(issue)

    def save_settings(self):
        if self._remember:
            QtCore.QSettings().setValue("patrol/geometry", self.appearance.save_geometry())
        if self._prefs and not self._prefs.flush():
            self._log("\n".join(self._prefs.last_warnings))

    def restore_settings(self):
        if not self.profile_box.isEnabled():
            return
        if W.QMessageBox.question(self, label("reset_ui"), label("reset_ask")) == W.QMessageBox.StandardButton.Yes:
            if self._cn:
                self.classic.combat_mode.setCurrentIndex(0)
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
        self.panel.set_identity(self._identity if self._cn else None)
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

    def _tool_profile(self):
        """The CN keyboard preset belongs to the active panel, not the profile selector."""
        return self.classic.profile_data if self._cn else config.profile_data(self.profile)

    def track_character(self, identity):
        last, self._last_read = self._last_read, None
        self._draft = None
        if not identity or identity.matched or not identity.job or not identity.name:
            return
        self._last_read = (identity.job, identity.name)
        if self._remember and last == self._last_read:
            try:
                self._draft = character_draft(self.profile, identity, self._tool_profile())
            except (OSError, ValueError) as exc:
                self._log(str(exc))

    def edit_draft(self):
        who = self._identity
        if not self.profile_box.isEnabled() or not who or who.matched:
            return
        profile = self._tool_profile()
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
        return ClassicPanel(self)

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
        self._paint_vitals(hud.get("hp"), hud.get("mp"))
        for key, gauge in (("hp", d.hp), ("mp", d.mp)):
            if hud.get(key + "_max") and hud.get(key + "_now") is not None:
                gauge.setFormat(f"{key.upper()}   {hud[key + '_now']} / {hud[key + '_max']}")
        self.draft_button.setText(label("draft"))
        self.draft_button.setEnabled(self.profile_box.isEnabled() and bool(
            who and who.job and who.name and not who.matched))
        for key, button in self.hud_fields.items():
            button.setText(label(key))
        self.hud_fields["offline_open"].setEnabled(not self._monitor)
        self.hud_fields["offline_save"].setEnabled(self._picture is not None)
        self.classic.sync()
