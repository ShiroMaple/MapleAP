"""PyInstaller build recipe for the local DEBUG application."""

import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(root))
from src.version import __version__
from tools._desktop_package import desktop_datas

datas = desktop_datas(root, root / "config/config_default.yaml")
datas.extend(collect_data_files("rapidocr_onnxruntime"))

name = "MSAP Debug"
analysis = Analysis(
    [str(root / "src/main.py")],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=[
        *collect_submodules("src"),
        *collect_submodules("resources.command_books"),
        *collect_submodules("ScreenCaptureKit"),
        "pynput.keyboard._darwin",
        "pynput.mouse._darwin",
    ],
    runtime_hooks=[str(root / "tools/macos_debug_runtime.py")],
    excludes=["PySide6", "pytest"],
)
archive = PYZ(analysis.pure)
executable = EXE(archive, analysis.scripts, [], exclude_binaries=True, name=name, console=False, debug=True)
collection = COLLECT(executable, analysis.binaries, analysis.datas, name=name)
app = BUNDLE(
    collection,
    name=f"{name}.app",
    icon=str(root / "resources/icons/MSAP.ico"),
    bundle_identifier="io.github.shiromaple.msap.debug",
    version=__version__,
    info_plist={
        "CFBundleDisplayName": name,
        "CFBundleVersion": os.environ["MSAP_DEBUG_BUILD_NUMBER"],
    },
)
