"""Keep the Windows x64 ONNX and Qt loaders on a single VC++ runtime."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
from typing import Iterable

# The v0.16.0 ONNX extension fails to initialize with Qt's 14.26 DLLs, even
# though all imports resolve. The oldest MSVCP140 tested successfully was 14.40.
MIN_VERSION = (14, 40)
ROOT_DLLS = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")
RUNTIME_DLLS = (*ROOT_DLLS, "msvcp140_2.dll")


def _runtime_version(name: str, data: bytes) -> tuple[int, ...]:
    try:
        import pefile
    except ImportError as exc:
        raise RuntimeError("Install pefile in the packaging environment to inspect Windows DLLs.") from exc

    try:
        with pefile.PE(data=data, fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != pefile.MACHINE_TYPE["IMAGE_FILE_MACHINE_AMD64"]:
                raise ValueError("expected an x64 DLL")
            if b"Wine builtin DLL" in data[:256]:
                raise ValueError("Wine built-in DLLs cannot be shipped to Windows")
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
            info = pe.VS_FIXEDFILEINFO[0]
            return (
                info.FileVersionMS >> 16, info.FileVersionMS & 0xFFFF,
                info.FileVersionLS >> 16, info.FileVersionLS & 0xFFFF,
            )
    except (pefile.PEFormatError, AttributeError, IndexError, ValueError) as exc:
        raise RuntimeError(f"Invalid VC++ runtime {name}: {exc}") from exc


def _verify_files(files: Iterable[tuple[str, bytes]]) -> str:
    versions = {}
    missing = set(ROOT_DLLS)
    for dest, data in files:
        missing.discard(dest.lower())
        version = _runtime_version(dest, data)
        if version[:2] < MIN_VERSION:
            floor = ".".join(map(str, MIN_VERSION))
            raise RuntimeError(f"{dest} is VC++ {version[0]}.{version[1]}. MSAP needs the x64 runtime >= {floor}.")
        versions[dest] = version
    if missing:
        raise RuntimeError(f"Missing VC++ runtime in the bundle root: {sorted(missing)}")
    if len(set(versions.values())) != 1:
        raise RuntimeError(f"Mixed VC++ runtime versions in the bundle: {versions}")
    return ".".join(map(str, next(iter(versions.values()))))


def runtime_sources() -> dict[str, str]:
    """Use the supplied x64 redist directory or the installed Windows runtime."""
    override = os.environ.get("MSAP_VC_REDIST_DIR")
    directory = Path(override) if override else Path(os.environ["SystemRoot"]) / "System32"
    directory = directory.resolve()
    paths = {name: directory / name for name in RUNTIME_DLLS}
    try:
        _verify_files((name, path.read_bytes()) for name, path in paths.items())
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"{exc}\nSet MSAP_VC_REDIST_DIR to a matching Microsoft x64 VC++ redist folder.") from exc
    return {name: str(path) for name, path in paths.items()}


def bind_runtime(
    binaries: Iterable[tuple[str, str, str]], sources: dict[str, str]
) -> list[tuple[str, str, str]]:
    """Replace all Qt/extension copies after Analysis and supply the root DLLs."""
    result = []
    for dest, path, kind in binaries:
        key = PureWindowsPath(dest).name.lower()
        if dest.lower() in sources:
            continue  # Root entries are emitted exactly once below.
        result.append((dest, sources.get(key, path), kind))
    result.extend((name, path, "BINARY") for name, path in sources.items())
    return result


def verify_runtime(exe_path: str) -> str:
    """Inspect the shipped bytes without depending on the build host's DLL search path."""
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(exe_path)
    return _verify_files(
        (key, archive.extract(key))
        for key in archive.toc
        if PureWindowsPath(key).name.lower() in RUNTIME_DLLS
    )
