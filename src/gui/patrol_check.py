"""Exercise the real GUI and packaged child process without game capture or input."""
from __future__ import annotations

import logging
from pathlib import Path
import sys

from src.core.config import config
from src.gui.app import Desktop, create_application, has_patrol_console
from src.gui.patrol_transport import PatrolTransport
from src.gui.qt_compat import QtCore
from src.version import __version__

logger = logging.getLogger("MSAP.DesktopCheck")


def _check_windows_runtime() -> None:
    """Load native dependencies without probing a window or polling the keyboard."""
    from rapidocr_onnxruntime import RapidOCR
    from src.capture.windows import WindowsCapturer
    from src.input.windows import WindowsDirectInput

    logger.info("Windows backends loaded: %s, %s, %s",
                WindowsCapturer.__name__, WindowsDirectInput.__name__, RapidOCR.__name__)


def _check_job(args: list[str]) -> str:
    # The diagnostics have no path to a live read-only run, even with a broken UI default.
    if args[-1:] != ["--read-only"] or "--execute" in args:
        raise RuntimeError("Expected read-only startup")
    expected = {"kind": "loadout_checked", "version": __version__}
    for field in ("profile", "job", "character"):
        expected[field] = args[args.index("--" + field) + 1]
    worker = PatrolTransport()
    loop = QtCore.QEventLoop()
    deadline = QtCore.QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    responses, codes = [], []
    worker.packet.connect(responses.append)
    worker.log.connect(logger.info)
    worker.finished.connect(codes.append)
    worker.finished.connect(loop.quit)
    deadline.start(45000)
    worker.start([*args[:-1], "--check-loadout"])
    if worker.busy:
        loop.exec()
    deadline.stop()
    if worker.busy:
        worker.request("close")
        raise TimeoutError("Offline loadout worker did not finish")
    if codes != [0] or responses != [expected]:
        raise RuntimeError(f"Invalid worker response for {expected['job']}: {codes!r}, {responses!r}")
    return expected["job"]


def _check_offline_tools(win, profile):
    """Also exercise lazily imported viewer tools in the actual frozen build."""
    from tempfile import TemporaryDirectory
    from src.core.patrol_performance import preset
    from src.earnings.reader import EarningsReader
    from src.gui.patrol_archive_dialog import ArchiveDialog
    from src.gui.map_manager import MapManagerDialog
    from src.core.map_survey import MapSurvey
    from src.vision.map_observation import MapObserver
    from src.vision.map_mosaic import MapMosaic
    from src.gui.patrol_performance_dialog import PerformanceDialog
    from src.gui.patrol_review import ReviewDialog
    from src.gui.patrol_wallet_dialog import WalletCalibrationDialog
    from src.replay.run_review import RunReview
    from src.earnings.offline import analyze_recording

    rates = win.dashboard.efficiency
    if win.dashboard.tabs.widget(2) is not rates:
        raise RuntimeError("Missing efficiency page")
    if win.preview_meter.session is not None or rates.meter.isEnabled():
        raise RuntimeError("Passive statistics require an active preview")
    rates.details.setChecked(True)
    rates.details.setChecked(False)
    if rates.activity is None or not callable(RunReview) or not callable(analyze_recording):
        raise RuntimeError("Missing review or activity tools")
    selected = preset(win.performance_preset)
    profile_data = config.profile_data(profile)
    with TemporaryDirectory() as folder:
        # macOS may place new temporary directories under /var -> /private/var.
        # Resolve only our own test directory, never a user-selected archive.
        root = Path(folder).resolve(strict=True)
        dialogs = [PerformanceDialog(win, selected.name), ArchiveDialog(win, root)]
        dialogs.append(ReviewDialog(win, None))
        maps = MapSurvey(profile_data, root=root)
        if not maps.available or maps.maps():
            raise RuntimeError("Missing client map configuration")
        MapObserver(profile_data)
        MapMosaic(profile_data["vision"]["minimap"]["mosaic"])
        dialogs.append(MapManagerDialog(win, maps, win.appearance.theme))
        maps.close()
        logger.info("Offline map manager and observation tools loaded")
        from src.earnings import HUD_SELECTIONS, earnings_config
        if profile in HUD_SELECTIONS:
            if not EarningsReader(earnings_config(profile, profile_data)).enabled:
                raise RuntimeError("Missing calibrated HUD reader")
            dialogs.append(WalletCalibrationDialog(profile_data, parent=win, root=root))
        for dialog in dialogs:
            dialog.reject()
            dialog.deleteLater()
    logger.info("Offline review, efficiency, archive and performance tools loaded")


def check_desktop(profile: str) -> list[str]:
    profile = profile or config.get("desktop_profile") or config.get("active_profile")
    classic = profile == "classic_cn"
    if (not classic and not has_patrol_console(profile)) or not config.switch_profile(profile, persist=False):
        raise ValueError(f"Unknown console profile: {profile!r}")
    if sys.platform == "win32":
        _check_windows_runtime()
    if not classic:
        from src.core.asset_pack import check_installation
        check_installation()
    if config.get("vision.player_identity"):
        # A successful import alone would miss absent ONNX model files.
        from src.vision.stat_checker import _get_ocr_engine
        _get_ocr_engine()
        logger.info("HUD recognition models loaded")
    from src.gui.route_editor import RouteEditorDialog
    from tools.native_routes import SinglePlan, edit_paired
    if not all(callable(item) for item in (RouteEditorDialog, SinglePlan, edit_paired)):
        raise RuntimeError("Native route editor unavailable")
    logger.info("Native single and paired editors loaded")
    app = create_application(["MSAP", "-platform", "offscreen"])
    if app.platformName() != "offscreen" or app.applicationVersion() != __version__:
        raise RuntimeError("Unexpected Qt platform or application version")
    desktop = Desktop()
    win = desktop.window
    try:
        app.processEvents()
        _check_offline_tools(win, profile)
        if classic:
            if (not win.isVisible() or win.source or win.transport.busy or win.run.isEnabled()
                    or win.manual.isEnabled() or not win.capture.isEnabled() or not win.layout_box.isVisible() or win.layout_box.currentText() != "Classic"
                    or config.get("vision.player_identity.reader") != "classic_hud"):
                raise RuntimeError("Unexpected CN offline desktop state")
            from src.decision.classic_patrol import ClassicRoute
            from tools.classic_actuator import _load_classic_config
            raw = config.profile_data(profile)
            _load_classic_config(raw)
            if not ClassicRoute(raw).options["enabled"] or not win.classic.isVisible():
                raise RuntimeError("Missing CN patrol controls")
            if (win.classic.current_combat_mode() != "target" or win.panel.cb_timer.isChecked()
                    or not win.sample_player.isVisible() or not win.dashboard.layers.isVisible()
                    or (win.classic.hp_pct.value(), win.classic.mp_pct.value()) != win.panel.defaults.supply
                    or win.classic.combo_record.currentData() != win.panel.defaults.record_mode
                    or not win.panel.isVisible() or not win.panel.run_mode_box.isVisible()
                    or not win.mode_switch.isVisible() or not win.panel.radio_read_only.isChecked()
                    or win.panel.radio_execute.isEnabled() or win.panel.env_tabs.count() != 4):
                raise RuntimeError("Unexpected CN offline defaults")
            return ["classic_cn (shared console and four route modes)"]
        if (not desktop.patrol or not win.isVisible() or win.state != "ready"
                or win.source is not None or win.transport.busy or win.plan is not None
                or win.panel.cb_timer.isChecked() or not win.panel.radio_execute.isChecked()):
            raise RuntimeError("Unexpected desktop startup state")
        # A packaging check explicitly opts out of execution before preparing any arguments.
        win.panel.radio_read_only.setChecked(True)
        jobs = []
        for i in range(win.panel.job_tabs.count()):
            win.panel.job_tabs.setCurrentIndex(i)
            if win.panel._active_job().local_preset:
                # These jobs have settings but no packaged player identity.
                # A real nameplate is mandatory even for the read-only worker.
                continue
            jobs.append(_check_job(win.panel.arguments()))
        if not jobs or len(set(jobs)) != len(jobs):
            raise RuntimeError("Expected distinct calibrated jobs")
        return jobs
    finally:
        win.close()
