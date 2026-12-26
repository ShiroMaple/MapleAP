"""
Shared PyInstaller spec generation, Win32 VSVersionInfo emission,
PE executable inspection, and recursive asset collection helpers.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PACKAGING_DIR = os.path.join(PROJECT_ROOT, "packaging")
RELEASE_DIR = os.path.join(PROJECT_ROOT, "release")
_IGNORED_DATA_FILENAMES = frozenset({".DS_Store", "Thumbs.db", "ehthumbs.db", "desktop.ini"})


def collect_command_book_hiddenimports() -> List[str]:
    """Enumerate all `resources.command_books.*` modules for frozen dynamic loading."""
    mods = ["resources.command_books"]
    pattern = os.path.join(PROJECT_ROOT, "resources", "command_books", "*.py")
    for path in sorted(glob.glob(pattern)):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem == "__init__":
            continue
        mods.append(f"resources.command_books.{stem}")
    return mods


def collect_directory_datas(rel_dir: str, ignore_names: Sequence[str] = ("__pycache__",)) -> List[Tuple[str, str]]:
    """
    Collect all files under `rel_dir` preserving exact relative subfolder structure
    as PyInstaller `(src_file, dest_dir)` tuples.
    """
    base_dir = os.path.join(PROJECT_ROOT, rel_dir)
    if not os.path.isdir(base_dir):
        return []
    pairs: List[Tuple[str, str]] = []
    ignore_set = set(ignore_names)
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = sorted(d for d in dirs if d not in ignore_set)
        for fname in sorted(files):
            if fname in _IGNORED_DATA_FILENAMES or fname.endswith((".pyc", ".pyo", ".tmp")):
                continue
            abs_file = os.path.join(root, fname).replace("\\", "/")
            rel_sub = os.path.relpath(root, PROJECT_ROOT).replace("\\", "/")
            pairs.append((abs_file, rel_sub))
    return pairs


def write_version_info_file(
    output_path: str,
    app_name: str,
    app_author: str,
    app_version: str,
    version_tuple: Tuple[int, int, int, int],
    file_description: str,
) -> str:
    """Write PyInstaller VSVersionInfo resource embedding author and version metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    v_str = f"{version_tuple[0]}.{version_tuple[1]}.{version_tuple[2]}.{version_tuple[3]}"
    content = f"""# UTF-8
#
# Auto-generated Windows PE version metadata for {app_name} ({app_version}) by {app_author}
#
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={version_tuple},
    prodvers={version_tuple},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '080404B0',
          [
            StringStruct('CompanyName', '{app_author}'),
            StringStruct('FileDescription', '{file_description}'),
            StringStruct('FileVersion', '{v_str}'),
            StringStruct('InternalName', '{app_name}'),
            StringStruct('LegalCopyright', 'Copyright (C) 2026 {app_author}'),
            StringStruct('OriginalFilename', '{app_name}.exe'),
            StringStruct('ProductName', '{app_name}'),
            StringStruct('ProductVersion', 'v{app_version}'),
            StringStruct('Comments', 'Author: {app_author}'),
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [0x0804, 1200, 0x0409, 1200])])
  ]
)
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path


def run_pyinstaller_build(
    spec_path: str,
    work_dir: str,
    exe_output_path: str,
    clean: bool = True,
) -> None:
    """Execute PyInstaller with clean staging directories and raise on build failure."""
    os.makedirs(RELEASE_DIR, exist_ok=True)
    if clean and os.path.isdir(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    if os.path.exists(exe_output_path):
        os.remove(exe_output_path)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        RELEASE_DIR,
        "--workpath",
        work_dir,
    ]
    if clean:
        cmd.append("--clean")
    cmd.append(spec_path)

    print(f"[Build] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"PyInstaller failed with exit code {proc.returncode}")


def inspect_pe_executable(
    exe_path: str,
    app_name: str,
    app_author: str,
    app_version: str,
    forbidden_modules: Iterable[str] = (),
    required_modules: Iterable[str] = (),
    required_data_substrings: Iterable[str] = (),
) -> Dict[str, object]:
    """
    Inspect a built PyInstaller single-file Windows EXE via PE bytes & CArchiveReader:
    - Confirm file exists & non-empty
    - Confirm embedded Win32 UAC manifest contains `requireAdministrator`
    - Confirm VersionInfo UTF-16LE strings include app_name, app_author, and v{app_version}
    - Confirm excluded modules did not leak into PYZ and required modules/data exist
    """
    if not os.path.isfile(exe_path):
        raise FileNotFoundError(f"Built executable not found: {exe_path}")

    size_bytes = os.path.getsize(exe_path)
    if size_bytes <= 0:
        raise RuntimeError(f"Executable is empty: {exe_path}")

    with open(exe_path, "rb") as f:
        raw_bytes = f.read()

    has_uac_manifest = bool(
        re.search(
            rb'<requestedExecutionLevel\b[^>]*\blevel=["\']requireAdministrator["\']',
            raw_bytes,
        )
    )

    from PyInstaller.archive.readers import CArchiveReader

    carch = CArchiveReader(exe_path)
    toc_keys = list(carch.toc.keys())
    pyz_toc: List[str] = []
    if "PYZ.pyz" in carch.toc:
        pyz = carch.open_embedded_archive("PYZ.pyz")
        pyz_toc = list(pyz.toc.keys())

    leaked: List[str] = []
    for mod in forbidden_modules:
        mod_low = mod.lower()
        for entry in pyz_toc:
            e_low = entry.lower()
            if e_low == mod_low or e_low.startswith(mod_low + "."):
                leaked.append(entry)
                break

    missing_modules: List[str] = []
    pyz_lower = {entry.lower() for entry in pyz_toc}
    for mod in required_modules:
        mod_low = mod.lower()
        if mod_low not in pyz_lower and not any(e.startswith(mod_low + ".") for e in pyz_lower):
            missing_modules.append(mod)

    toc_norm = [k.replace("\\", "/").lower() for k in toc_keys]
    missing_data: List[str] = []
    for sub in required_data_substrings:
        sub_low = sub.replace("\\", "/").lower()
        if not any(sub_low in k for k in toc_norm):
            missing_data.append(sub)

    has_version_strings = (
        app_author.encode("utf-16le") in raw_bytes
        and f"v{app_version}".encode("utf-16le") in raw_bytes
        and app_name.encode("utf-16le") in raw_bytes
    )

    data_entries = [k for k in toc_keys if k.replace("\\", "/").startswith(("config", "resources", "assets", "rapidocr"))]
    summary: Dict[str, object] = {
        "exe_path": exe_path,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "has_uac_manifest": has_uac_manifest,
        "has_version_strings": has_version_strings,
        "pyz_module_count": len(pyz_toc),
        "bundled_data_count": len(data_entries),
        "leaked_heavy_modules": leaked,
        "missing_required_modules": missing_modules,
        "missing_required_data": missing_data,
    }
    if not has_uac_manifest:
        raise RuntimeError("Missing UAC `requireAdministrator` manifest in packaged EXE!")
    if not has_version_strings:
        raise RuntimeError(f"Missing embedded version/author metadata ({app_author} / v{app_version}) in packaged EXE!")
    if leaked:
        raise RuntimeError(f"Excluded modules leaked into PYZ archive: {leaked}")
    if missing_modules:
        raise RuntimeError(f"Required modules missing from PYZ archive: {missing_modules}")
    if missing_data:
        raise RuntimeError(f"Required bundled assets missing from EXE CArchive: {missing_data}")
    return summary
