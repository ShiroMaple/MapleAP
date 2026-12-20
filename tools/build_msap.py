"""
Standalone build & verification pipeline for packaging the main MSAP desktop application
into a self-contained Windows administrator-elevated single-file executable (`release/MSAP.exe`).

Metadata:
- Product Name: MSAP
- Author / Company: SRMP
- Version: 0.1.0 (v0.1.0)
"""

from __future__ import annotations

import argparse
import os
import pkgutil
import sys
from typing import Iterable, List, Tuple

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
    collect_directory_datas,
    inspect_pe_executable,
    run_pyinstaller_build,
    write_version_info_file,
)

BUILD_WORK_DIR = os.path.join(PROJECT_ROOT, "build", "msap")
ICON_PATH = os.path.join(PROJECT_ROOT, "resources", "icons", "MSAP.ico")
VERSION_INFO_PATH = os.path.join(PACKAGING_DIR, "MSAP_version.txt")
SPEC_PATH = os.path.join(PACKAGING_DIR, "MSAP.spec")
EXE_OUTPUT_PATH = os.path.join(RELEASE_DIR, "MSAP.exe")

APP_NAME = "MSAP"
APP_AUTHOR = "SRMP"
APP_VERSION = "0.1.0"
APP_VERSION_TUPLE = (0, 1, 0, 0)

REQUIRED_MODULES: Tuple[str, ...] = (
    "src.gui.main_window",
    "src.vision.detector",
    "src.decision.single_platform",
    "tools.trial_v127",
    "benchmarks.mobs.v11.protocol",
    "onnxruntime",
    "rapidocr_onnxruntime",
)

EXPLICIT_TRIAL_HIDDENIMPORTS: Tuple[str, ...] = (
    "tools.trial_v127",
    "benchmarks.mobs.v11.protocol",
)

# Exclude test/dev tools, duplicate Qt bindings, and unused ML frameworks / heavy Qt6 modules
MAIN_EXCLUDES: List[str] = [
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
    """Enumerate all internal `src.*` submodules cleanly."""
    mods: List[str] = ["src"]
    src_root = os.path.join(PROJECT_ROOT, "src")
    for _importer, name, _ispkg in pkgutil.walk_packages([src_root], prefix="src."):
        mods.append(name)
    return sorted(set(mods))


def _collect_msap_datas() -> List[Tuple[str, str]]:
    """Collect bundled configs, pre-cached map topologies, assets, RapidOCR models, and icons."""
    from PyInstaller.utils.hooks import collect_data_files

    datas: List[Tuple[str, str]] = [
        (os.path.join(PROJECT_ROOT, "config", "config_default.yaml").replace("\\", "/"), "config"),
        (os.path.join(PROJECT_ROOT, "resources", "i18n", "*.yaml").replace("\\", "/"), "resources/i18n"),
        (os.path.join(PROJECT_ROOT, "resources", "command_books", "*.py").replace("\\", "/"), "resources/command_books"),
        (ICON_PATH.replace("\\", "/"), "resources/icons"),
    ]
    datas.extend(collect_directory_datas("config/profiles"))
    datas.extend(collect_directory_datas("config/maps"))
    datas.extend(collect_directory_datas("assets"))
    datas.extend(collect_directory_datas("resources/routines"))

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
                "win32ui",
                "pywintypes",
            ]
        )
    )

    entry_script = os.path.join(PROJECT_ROOT, "src", "main.py").replace("\\", "/")
    root_posix = PROJECT_ROOT.replace("\\", "/")
    icon_posix = ICON_PATH.replace("\\", "/")
    ver_posix = VERSION_INFO_PATH.replace("\\", "/")
    datas = _collect_msap_datas()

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
    excludes={MAIN_EXCLUDES!r},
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
    upx=False,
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


def get_required_data_substrings() -> Tuple[str, ...]:
    """Return normalized archive path substrings that must exist in release/MSAP.exe."""
    required: List[str] = [
        "config/config_default.yaml",
        "config/profiles/mscw_classic.yaml",
        "assets/models/mob_yolov8n.onnx",
        "assets/templates/profiles/mscw_classic/minimap_tl_template.png",
        "assets/templates/profiles/mscw_classic/minimap_br_template.png",
        "assets/templates/profiles/mscw_classic/player_template.png",
        "assets/templates/profiles/mscw_classic/monsters/appearance.json",
        "resources/routines/",
        "rapidocr_onnxruntime/config.yaml",
        "rapidocr_onnxruntime/models/",
    ]
    mscw_cfg_dir = os.path.join(PROJECT_ROOT, "config", "profiles", "mscw_classic")
    if not os.path.isdir(mscw_cfg_dir):
        raise FileNotFoundError(f"Missing required profile config directory: {mscw_cfg_dir}")
    yaml_entries = [
        f"config/profiles/mscw_classic/{fname}"
        for fname in sorted(os.listdir(mscw_cfg_dir))
        if fname.endswith((".yaml", ".yml")) and os.path.isfile(os.path.join(mscw_cfg_dir, fname))
    ]
    if not yaml_entries:
        raise FileNotFoundError(f"No YAML files found in {mscw_cfg_dir}")
    required.extend(yaml_entries)

    mscw_tpl_dir = os.path.join(PROJECT_ROOT, "assets", "templates", "profiles", "mscw_classic")
    if not os.path.isdir(mscw_tpl_dir):
        raise FileNotFoundError(f"Missing required profile templates directory: {mscw_tpl_dir}")
    tpl_subdirs = [
        f"assets/templates/profiles/mscw_classic/{entry}/"
        for entry in sorted(os.listdir(mscw_tpl_dir))
        if entry != "__pycache__" and os.path.isdir(os.path.join(mscw_tpl_dir, entry))
    ]
    if not tpl_subdirs:
        raise FileNotFoundError(f"No template subdirectories found in {mscw_tpl_dir}")
    required.extend(tpl_subdirs)
    return tuple(required)


def verify_packaged_exe(
    exe_path: str = EXE_OUTPUT_PATH,
    forbidden_modules: Iterable[str] = ("pytest", "PySide6", "shiboken6", "torch", "ultralytics"),
) -> dict:
    """Verify PE UAC manifest, metadata, core vision/OCR/decision modules, and bundled configs/templates."""
    return inspect_pe_executable(
        exe_path=exe_path,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        forbidden_modules=forbidden_modules,
        required_modules=REQUIRED_MODULES,
        required_data_substrings=get_required_data_substrings(),
    )


def build_exe(clean: bool = True) -> dict:
    """Run full MSAP icon/version/spec generation, PyInstaller build, and PE verification."""
    icon = generate_app_icon()
    ver = write_version_info_file(
        output_path=VERSION_INFO_PATH,
        app_name=APP_NAME,
        app_author=APP_AUTHOR,
        app_version=APP_VERSION,
        version_tuple=APP_VERSION_TUPLE,
        file_description=f"{APP_NAME} - MapleStory Worlds Automation Framework",
    )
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
    parser = argparse.ArgumentParser(description="Build standalone single-file MSAP.exe in release/")
    parser.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller work cache")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing release/MSAP.exe")
    args = parser.parse_args()

    if args.verify_only:
        summary = verify_packaged_exe(EXE_OUTPUT_PATH)
        print(f"[Verify] OK: {summary}")
        return 0

    build_exe(clean=not args.no_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
