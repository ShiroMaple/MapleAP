"""
Standalone build & verification pipeline for packaging `buff_timer` into a self-contained
Windows administrator-elevated single-file executable (`release/MASP_Buffer.exe`).

Metadata:
- Product Name: MASP_Buffer
- Author / Company: SRMP
- Version: 0.1.0 (v0.1.0)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, List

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
    write_version_info_file as _write_common_version_info,
)

BUILD_WORK_DIR = os.path.join(PROJECT_ROOT, "build", "masp_buffer")
ICON_PATH = os.path.join(PROJECT_ROOT, "resources", "icons", "MASP_Buffer.ico")
VERSION_INFO_PATH = os.path.join(PACKAGING_DIR, "MASP_Buffer_version.txt")
SPEC_PATH = os.path.join(PACKAGING_DIR, "MASP_Buffer.spec")
EXE_OUTPUT_PATH = os.path.join(RELEASE_DIR, "MASP_Buffer.exe")

APP_NAME = "MASP_Buffer"
APP_AUTHOR = "SRMP"
APP_VERSION = "0.1.0"
APP_VERSION_TUPLE = (0, 1, 0, 0)

# Heavy vision / AI / unused Qt submodules excluded so MASP_Buffer stays fast and compact
HEAVY_EXCLUDES: List[str] = [
    "cv2",
    "numpy",
    "onnxruntime",
    "rapidocr_onnxruntime",
    "onnx",
    "mss",
    "pyautogui",
    "pyscreeze",
    "pymsgbox",
    "pytweening",
    "mouseinfo",
    "pyperclip",
    "pynput",
    "PIL",
    "Pillow",
    "scipy",
    "matplotlib",
    "torch",
    "torchvision",
    "ultralytics",
    "pandas",
    "pytest",
    "IPython",
    "tkinter",
    "_tkinter",
    "unittest",
    "pydoc",
    "doctest",
    "PySide6",
    "shiboken6",
    "win32com",
    "win32gui",
    "win32api",
    "win32con",
    "win32process",
    "pythoncom",
    "pywintypes",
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
    """Render a crisp multi-resolution Windows `.ico` emblem for MASP_Buffer."""
    from PIL import Image, ImageDraw

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=52,
        fill=(22, 26, 34, 255),
        outline=(71, 85, 105, 255),
        width=6,
    )
    draw.rounded_rectangle(
        [26, 26, size - 26, size - 26],
        radius=40,
        outline=(245, 158, 11, 140),
        width=3,
    )

    ring_box = [46, 46, size - 46, size - 46]
    draw.arc(ring_box, start=0, end=360, fill=(51, 65, 85, 220), width=16)
    draw.arc(ring_box, start=-90, end=195, fill=(245, 158, 11, 255), width=16)
    draw.ellipse([70, 70, size - 70, size - 70], fill=(15, 23, 42, 255))

    cx, cy = size // 2, size // 2
    crystal = [(cx, cy - 42), (cx + 30, cy - 6), (cx, cy + 42), (cx - 30, cy - 6)]
    draw.polygon(crystal, fill=(56, 189, 248, 235), outline=(224, 242, 254, 255))
    draw.line([(cx, cy + 2), (cx, cy - 30)], fill=(251, 191, 36, 255), width=9)
    draw.line([(cx - 2, cy + 2), (cx + 26, cy + 14)], fill=(251, 191, 36, 255), width=9)
    draw.ellipse([cx - 8, cy - 6, cx + 8, cy + 10], fill=(255, 255, 255, 255))
    draw.ellipse([186, 46, 212, 72], fill=(34, 197, 94, 255), outline=(22, 26, 34, 255), width=3)

    img.save(
        output_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return output_path


def write_version_info_file(output_path: str = VERSION_INFO_PATH) -> str:
    """Write PyInstaller VSVersionInfo resource embedding author SRMP and version v0.1.0."""
    return _write_common_version_info(
        output_path=output_path,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        version_tuple=APP_VERSION_TUPLE,
        file_description=f"{APP_NAME} - Standalone Timed Buff Assistant",
    )


def write_spec_file(output_path: str = SPEC_PATH) -> str:
    """Write reproducible PyInstaller `.spec` configured for single-file GUI + UAC Admin."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    hidden = [
        "src.buff_app",
        "src.capture.win32_window",
        "src.combat.base",
        "src.combat.buff_scheduler",
        "src.combat.jump_throw",
        "src.combat.loader",
        "src.combat.physics",
        "src.core.app_bootstrap",
        "src.core.config",
        "src.core.context",
        "src.core.elevation",
        "src.core.event_bus",
        "src.core.i18n",
        "src.core.paths",
        "src.gui.buff_editor",
        "src.gui.hotkey_button",
        "src.gui.qt_compat",
        "src.gui.theme",
        "src.input",
        "src.input.base",
        "src.input.humanizer",
        "src.input.windows",
        "src.safety.focus_guard",
        "yaml",
        *collect_command_book_hiddenimports(),
    ]

    entry_script = os.path.join(PROJECT_ROOT, "buff_timer.py").replace("\\", "/")
    root_posix = PROJECT_ROOT.replace("\\", "/")
    icon_posix = ICON_PATH.replace("\\", "/")
    ver_posix = VERSION_INFO_PATH.replace("\\", "/")

    datas = [
        (os.path.join(PROJECT_ROOT, "config", "config_default.yaml").replace("\\", "/"), "config"),
        (os.path.join(PROJECT_ROOT, "config", "profiles", "*.yaml").replace("\\", "/"), "config/profiles"),
        (os.path.join(PROJECT_ROOT, "resources", "i18n", "*.yaml").replace("\\", "/"), "resources/i18n"),
        (os.path.join(PROJECT_ROOT, "resources", "command_books", "*.py").replace("\\", "/"), "resources/command_books"),
        (icon_posix, "resources/icons"),
    ]

    spec_text = f"""# -*- mode: python ; coding: utf-8 -*-
# Auto-generated PyInstaller spec for {APP_NAME} v{APP_VERSION} by {APP_AUTHOR}

block_cipher = None

a = Analysis(
    [{entry_script!r}],
    pathex=[{root_posix!r}],
    binaries=[],
    datas={datas!r},
    hiddenimports={hidden!r},
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={HEAVY_EXCLUDES!r},
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name={APP_NAME!r},
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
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


def verify_packaged_exe(
    exe_path: str = EXE_OUTPUT_PATH,
    forbidden_modules: Iterable[str] = ("cv2", "numpy", "onnxruntime", "pyautogui", "PIL"),
) -> dict:
    """Verify UAC manifest, metadata, and excluded heavy AI/vision packages."""
    return inspect_pe_executable(
        exe_path=exe_path,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        forbidden_modules=forbidden_modules,
    )


def build_exe(clean: bool = True) -> dict:
    """Run full icon/version/spec generation, PyInstaller build, and PE verification."""
    icon = generate_app_icon()
    ver = write_version_info_file()
    spec = write_spec_file()
    print(f"[Build] Generated icon: {icon}")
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
    parser = argparse.ArgumentParser(description="Build standalone MASP_Buffer.exe in release/")
    parser.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller work cache")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing release/MASP_Buffer.exe")
    args = parser.parse_args()

    if args.verify_only:
        summary = verify_packaged_exe(EXE_OUTPUT_PATH)
        print(f"[Verify] OK: {summary}")
        return 0

    build_exe(clean=not args.no_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
