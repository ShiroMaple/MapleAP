"""
Standalone build & verification pipeline for packaging the main MSAP desktop application
into a Windows administrator-elevated single-file program (`release/MSAP.exe`).
The default portable ZIP includes a separate, updatable game asset directory.

Metadata:
- Product Name: MSAP
- Author / Company: SRMP
- Version: src.version
"""

from __future__ import annotations

import argparse
import os
import pkgutil
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_PROJ_ROOT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _build_common import (
    PACKAGING_DIR,
    PROJECT_ROOT,
    RELEASE_DIR,
    collect_command_book_hiddenimports,
    inspect_pe_executable,
    run_pyinstaller_build,
    write_version_info_file,
)
from _desktop_package import config_files, desktop_datas, verify_desktop_data
from _msvc_runtime import ROOT_DLLS, runtime_sources, verify_runtime
from src.version import __version__

BUILD_WORK_DIR = os.path.join(PROJECT_ROOT, "build", "msap")
ICON_PATH = os.path.join(PROJECT_ROOT, "resources", "icons", "MSAP.ico")
VERSION_INFO_PATH = os.path.join(PACKAGING_DIR, "MSAP_version.txt")
SPEC_PATH = os.path.join(PACKAGING_DIR, "MSAP.spec")
EXE_OUTPUT_PATH = os.path.join(RELEASE_DIR, "MSAP.exe")

APP_NAME = "MSAP"
APP_AUTHOR = "SRMP"
APP_VERSION = __version__
APP_VERSION_TUPLE = (*map(int, APP_VERSION.split(".")), 0)

CPP_RUNTIME = ROOT_DLLS
EXPLICIT_TRIAL_HIDDENIMPORTS = (
    "tools.trial_v127",
    "benchmarks.mobs.v11.protocol",
    "tools.trial_v15",
    "tools.patrol_worker",
    "tools.classic_session",
    "tools.classic_actuator",
    "tools.patrol_winpipe",
    "tools.patrol_platform",
    "tools.patrol_annotation",
    "tools.patrol_bounds_editor",
    "tools.paired_editor",
    "tools.patrol_assist",
    "tools.manual_review",
    "tools.patrol_macros",
    "tools.patrol_handoff",
    "tools.patrol_journal",
)

REQUIRED_MODULES: Tuple[str, ...] = (
    "src.gui.main_window",
    "src.gui.patrol_window",
    "src.gui.classic_panel",
    "src.gui.patrol_panel",
    "src.gui.patrol_theme",
    "src.gui.patrol_appearance",
    "src.gui.patrol_form",
    "src.gui.patrol_transport",
    "src.gui.patrol_check",
    "src.gui.map_manager",
    "src.gui.route_editor",
    "src.gui.route_channel",
    "src.decision.route_marks",
    "src.decision.route_map",
    "tools.native_routes",
    "tools.route_channel",
    "src.core.map_survey",
    "src.core.map_frames",
    "src.core.map_store",
    "src.vision.map_observation",
    "src.vision.map_mosaic",
    "src.decision.minimap_scroll",
    "src.gui.player_samples",
    "src.core.player_samples",
    "src.core.frame_work",
    "src.core.load_budget",
    "src.decision.player_evidence",
    "src.decision.position_fusion",
    "src.decision.mscw_position",
    "src.vision.position_observation",
    "src.decision.platform_search",
    "src.decision.stationary_pipeline",
    "src.safety.supply",
    "src.vision.edge_targets",
    "src.telemetry.runtime",
    "src.telemetry.metrics",
    "src.telemetry.effectiveness",
    "src.telemetry.model",
    "src.telemetry.storage",
    "src.telemetry.startup",
    "src.telemetry.view",
    "src.core.game_view",
    "src.replay.incidents",
    "src.replay.incidents_archive",
    "src.replay.run_review",
    "src.replay.review_source",
    "src.gui.patrol_review",
    "src.gui.patrol_evidence",
    "src.gui.patrol_efficiency",
    "src.gui.patrol_preview_meter",
    "src.gui.patrol_efficiency_history",
    "src.gui.patrol_activity",
    "src.gui.patrol_verdict",
    "src.gui.patrol_wallet_dialog",
    "src.gui.patrol_settlement_dialog",
    "src.earnings.session",
    "src.earnings.offline",
    "src.earnings.reader",
    "src.earnings.wallet",
    "src.earnings.report",
    "src.earnings.activity",
    "src.replay.verdicts",
    "src.telemetry.combat_review",
    "src.core.patrol_performance",
    "src.core.manual_recording",
    "src.core.profile_archive",
    "src.gui.patrol_archive_dialog",
    "src.gui.patrol_performance_dialog",
    "src.vision.player_samples",
    "src.version",
    "src.capture.windows",
    "src.input.windows",
    "src.vision.detector",
    "src.decision.single_platform",
    *EXPLICIT_TRIAL_HIDDENIMPORTS,
    "onnxruntime",
    "rapidocr_onnxruntime",
)

# Exclude test/dev tools, duplicate Qt bindings, and unused ML frameworks / heavy Qt6 modules
MAIN_EXCLUDES: List[str] = [
    "mcp",
    "tools.mapleap_mcp",
    "tools.replay_patrol",
    # The desktop needs the local recording viewer. Keep the development
    # planner, journal comparison tools and MCP reader outside the executable.
    "src.replay.compare",
    "src.replay.pixels",
    "src.replay.classic_pixels",
    "src.replay.records",
    "src.replay.suite",
    "src.telemetry.reader",
    "pytest",
    "_pytest",
    "IPython",
    "tkinter",
    "_tkinter",
    "pydoc",
    "doctest",
    "PySide6",
    "shiboken6",
    "torch",
    "torchvision",
    "ultralytics",
    "scipy",
    "matplotlib",
    "pandas",
    "PyQt6.QtNetwork",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineQuick",
    "PyQt6.QtMultimedia",
    "PyQt6.QtMultimediaWidgets",
    "PyQt6.QtQml",
    "PyQt6.QtQuick",
    "PyQt6.QtQuickWidgets",
    "PyQt6.Qt3DCore",
    "PyQt6.Qt3DRender",
    "PyQt6.QtCharts",
    "PyQt6.QtDataVisualization",
    "PyQt6.QtSql",
    "PyQt6.QtTest",
    "PyQt6.QtXml",
    "PyQt6.QtPrintSupport",
    "PyQt6.QtOpenGL",
    "PyQt6.QtOpenGLWidgets",
    "PyQt6.QtPdf",
    "PyQt6.QtPdfWidgets",
    "PyQt6.QtSvg",
    "PyQt6.QtSvgWidgets",
    "PyQt6.QtDesigner",
    "PyQt6.QtHelp",
    "PyQt6.QtBluetooth",
    "PyQt6.QtPositioning",
    "PyQt6.QtSensors",
    "PyQt6.QtSerialPort",
    "PyQt6.QtWebChannel",
    "PyQt6.QtWebSockets",
]


def generate_app_icon(output_path: str = ICON_PATH) -> str:
    """Render a multi-resolution crimson-maple & sky-cyan shield Windows `.ico` for MSAP."""
    from PIL import Image, ImageDraw

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer dark slate metallic rounded frame
    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=52,
        fill=(18, 22, 31, 255),
        outline=(59, 130, 246, 210),
        width=6,
    )

    # Inner glowing crimson-orange border ring
    draw.rounded_rectangle(
        [26, 26, size - 26, size - 26],
        radius=40,
        outline=(239, 68, 68, 150),
        width=3,
    )

    cx, cy = size // 2, size // 2
    # Autopilot reticle circle + ticks
    draw.ellipse([48, 48, size - 48, size - 48], fill=(15, 23, 42, 245), outline=(56, 189, 248, 200), width=5)
    for x1, y1, x2, y2 in (
        (cx, 36, cx, 62),
        (cx, size - 62, cx, size - 36),
        (36, cy, 62, cy),
        (size - 62, cy, size - 36, cy),
    ):
        draw.line([(x1, y1), (x2, y2)], fill=(96, 165, 250, 240), width=6)

    # Stylized crimson Maple leaf emblem centered inside the reticle
    maple_poly = [
        (cx, cy - 62),
        (cx + 14, cy - 30),
        (cx + 42, cy - 44),
        (cx + 28, cy - 12),
        (cx + 58, cy + 4),
        (cx + 24, cy + 20),
        (cx + 30, cy + 42),
        (cx + 7, cy + 32),
        (cx + 6, cy + 62),
        (cx - 6, cy + 62),
        (cx - 7, cy + 32),
        (cx - 30, cy + 42),
        (cx - 24, cy + 20),
        (cx - 58, cy + 4),
        (cx - 28, cy - 12),
        (cx - 42, cy - 44),
        (cx - 14, cy - 30),
    ]
    draw.polygon(maple_poly, fill=(239, 68, 68, 255), outline=(254, 202, 202, 255))

    # Crisp sky-blue autopilot core dot at leaf center
    draw.ellipse([cx - 8, cy - 4, cx + 8, cy + 12], fill=(56, 189, 248, 255), outline=(255, 255, 255, 255), width=2)

    img.save(
        output_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return output_path


def _collect_src_hiddenimports() -> List[str]:
    """Keep the game worker's publisher separate from development-only readers."""
    mods: List[str] = ["src"]
    src_root = os.path.join(PROJECT_ROOT, "src")
    for _importer, name, _ispkg in pkgutil.walk_packages([src_root], prefix="src."):
        if not any(name == part or name.startswith(part + ".") for part in MAIN_EXCLUDES):
            mods.append(name)
    return sorted(set(mods))


def _windows_defaults() -> str:
    """Start new portable installations on the calibrated console, keeping user overrides."""
    source = Path(PROJECT_ROOT) / "config" / "config_default.yaml"
    defaults = yaml.safe_load(source.read_text(encoding="utf-8"))
    defaults["active_profile"] = defaults["desktop_profile"]
    output = Path(PROJECT_ROOT) / "build" / "windows-defaults" / source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(defaults, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return output.as_posix()


def _collect_msap_datas() -> List[Tuple[str, str]]:
    """Keep game assets and user-specific files out of the desktop executable."""
    from PyInstaller.utils.hooks import collect_data_files

    datas = desktop_datas(Path(PROJECT_ROOT), Path(_windows_defaults()))

    # RapidOCR bundles YAML config + PP-OCRv4 ONNX models + dictionaries inside its package dir
    for src_f, dest_dir in collect_data_files("rapidocr_onnxruntime", include_py_files=False):
        datas.append((src_f.replace("\\", "/"), dest_dir.replace("\\", "/")))
    return datas


def write_spec_file(output_path: str = SPEC_PATH) -> str:
    """Write reproducible PyInstaller `.spec` configured for single-file GUI MSAP + UAC Admin."""
    from PyInstaller.utils.hooks import collect_submodules

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    hidden = sorted(
        set(
            [
                *_collect_src_hiddenimports(),
                *collect_command_book_hiddenimports(),
                *collect_submodules("rapidocr_onnxruntime"),
                *collect_submodules(
                    "onnxruntime",
                    filter=lambda name: name == "onnxruntime" or name.startswith("onnxruntime.capi"),
                ),
                *EXPLICIT_TRIAL_HIDDENIMPORTS,
                "cv2",
                "numpy",
                "mss",
                "pyautogui",
                "pynput",
                "pynput.keyboard",
                "pynput.mouse",
                "PIL",
                "PIL.Image",
                "yaml",
                "winsound",
                "win32api",
                "win32con",
                "win32gui",
                "win32process",
                "pywintypes",
            ]
        )
    )

    entry_script = os.path.join(PROJECT_ROOT, "src", "main.py").replace("\\", "/")
    root_posix = PROJECT_ROOT.replace("\\", "/")
    icon_posix = ICON_PATH.replace("\\", "/")
    ver_posix = VERSION_INFO_PATH.replace("\\", "/")
    datas = _collect_msap_datas()
    # Qt and the Python interpreter can carry incompatible copies of these DLLs.
    runtime = runtime_sources() if sys.platform == "win32" else {}
    binaries = [(path, ".") for path in runtime.values()]

    spec_text = f"""# -*- mode: python ; coding: utf-8 -*-
# Auto-generated PyInstaller spec for {APP_NAME} v{APP_VERSION} by {APP_AUTHOR}

import sys
sys.path.insert(0, {_THIS_DIR!r})
from _msvc_runtime import bind_runtime

block_cipher = None

a = Analysis(
    [{entry_script!r}],
    pathex=[{root_posix!r}],
    binaries={binaries!r},
    datas={datas!r},
    hiddenimports={hidden!r},
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={MAIN_EXCLUDES!r},
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

a.binaries = bind_runtime(a.binaries, {runtime!r})
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [("X utf8", None, "OPTION")],
    name={APP_NAME!r},
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude={list(runtime)!r},
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    uac_admin=True,
    icon={icon_posix!r},
    version={ver_posix!r},
)
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(spec_text)
    return output_path


def get_required_data_substrings() -> Tuple[str, ...]:
    """Return normalized archive path substrings that must exist in release/MSAP.exe."""
    return (
        "config/config_default.yaml",
        *config_files(Path(PROJECT_ROOT)),
        "resources/routines/sample.csv",
        "rapidocr_onnxruntime/config.yaml",
        "rapidocr_onnxruntime/models/",
        "onnxruntime/capi/onnxruntime_pybind11_state",
    )


def verify_packaged_exe(
    exe_path: str = EXE_OUTPUT_PATH,
    forbidden_modules: Iterable[str] = ("pytest", "PySide6", "shiboken6", "torch", "ultralytics"),
) -> dict:
    """Verify PE UAC manifest, metadata, core vision/OCR/decision modules, and the standalone configuration."""
    summary = inspect_pe_executable(
        exe_path=exe_path,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        forbidden_modules=forbidden_modules,
        required_modules=REQUIRED_MODULES,
        required_data_substrings=get_required_data_substrings(),
    )
    from PyInstaller.archive.readers import CArchiveReader
    files = {key.replace("\\", "/").lower() for key in CArchiveReader(exe_path).toc}
    missing = set(CPP_RUNTIME) - files
    if missing:
        raise RuntimeError(f"Missing C++ runtime at archive root: {sorted(missing)}")
    verify_desktop_data(files, Path(PROJECT_ROOT))
    summary["vc_runtime"] = verify_runtime(exe_path)
    return summary


def build_exe(clean: bool = True) -> dict:
    """Run full MSAP icon/version/spec generation, PyInstaller build, and PE verification."""
    icon = ICON_PATH if Path(ICON_PATH).is_file() else generate_app_icon()
    ver = write_version_info_file(
        output_path=VERSION_INFO_PATH,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        version_tuple=APP_VERSION_TUPLE,
        file_description=f"{APP_NAME} - MapleStory Worlds Automation Framework",
    )
    spec = write_spec_file()
    print(f"[Build] Using icon: {icon}")
    print(f"[Build] Generated version info: {ver}")
    print(f"[Build] Generated spec: {spec}")

    run_pyinstaller_build(
        spec_path=spec,
        work_dir=BUILD_WORK_DIR,
        exe_output_path=EXE_OUTPUT_PATH,
        clean=clean,
    )
    summary = verify_packaged_exe(EXE_OUTPUT_PATH)
    print(f"[Verify] Built & verified successfully: {summary}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MSAP.exe and the complete portable Windows ZIP in release/")
    parser.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller work cache")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify-only", action="store_true", help="Verify outputs without replacing them")
    operation.add_argument("--bundle-only", action="store_true", help="Repackage the existing verified MSAP.exe")
    parser.add_argument("--exe-only", action="store_true", help="Build or check just the single-file executable")
    args = parser.parse_args()
    if args.bundle_only and args.exe_only:
        parser.error("--bundle-only and --exe-only cannot be combined")

    if args.verify_only or args.bundle_only:
        summary = verify_packaged_exe(EXE_OUTPUT_PATH)
        print(f"[Verify] OK: {summary}")
    else:
        build_exe(clean=not args.no_clean)
    if not args.exe_only:
        from tools._windows_bundle import windows_bundle

        info = windows_bundle(Path(EXE_OUTPUT_PATH), Path(PROJECT_ROOT), APP_VERSION, verify_only=args.verify_only)
        print(f"[Portable] Verified: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
