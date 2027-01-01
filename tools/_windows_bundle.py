"""Build the portable Windows ZIP from verified program and source assets only."""

from __future__ import annotations

from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.build_assets import build_assets

_LAUNCHERS = {
    "Open-Classic-CN.cmd": "classic_cn",
    "Open-MSCW-Classic.cmd": "mscw_classic",
    "Open-MSCW-Modern.cmd": "mscw_modern",
}


def _read_text(project: Path, name: str) -> str:
    path = project / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked release document: {name}")
    return path.read_text(encoding="utf-8")


def _files(exe: Path, project: Path, assets: Path, manifest: dict, version: str) -> dict[str, bytes | Path]:
    # Never walk release/ or a player's existing portable installation.
    files: dict[str, bytes | Path] = {"MSAP.exe": exe}
    for name, profile in _LAUNCHERS.items():
        cmd = '@echo off\r\ncd /d "%~dp0"\r\nstart "" "%~dp0MSAP.exe" --profile ' + profile + "\r\n"
        files[name] = cmd.encode("ascii")
    guide = _read_text(project, "V019_INTEGRATION.md")
    # Stamp the title only. Historical release notes must keep their own versions.
    guide = re.sub(r"^# MapleAP(?: V\d+\.\d+\.\d+)? · Windows x64 ", f"# MapleAP V{version} · Windows x64 ", guide)
    files["使用说明.md"] = guide.encode("utf-8")
    parity = _read_text(project, "VERSION_PARITY.md")
    # Offline CLI and source links in the developer guide are not portable files.
    files["VERSION_PARITY.md"] = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", parity).encode("utf-8")
    files["EFFICIENCY.md"] = _read_text(project, "EFFICIENCY.md").encode("utf-8")
    files["TEMPLATE_MANAGER.md"] = _read_text(project, "TEMPLATE_MANAGER.md").encode("utf-8")
    evidence = _read_text(project, "MONSTER_EVIDENCE.md")
    # These files are embedded in the program, not loose config files.
    evidence = re.sub(r"\[([^\]]+)\]\(config/profiles/[^)]+\)", r"\1（程序内置）", evidence)
    files["MONSTER_EVIDENCE.md"] = evidence.encode("utf-8")
    for key in ("manifest.json", *manifest["files"]):
        path = assets / key
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(assets.resolve())
                or path.relative_to(assets).as_posix() != key or ".." in path.parts):
            raise ValueError(f"Unexpected asset path: {key}")
        files["assets/" + key] = path
    return files


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _verify(archive: Path, name: str, files: dict[str, bytes | Path]) -> None:
    expected = {f"{name}/{key}": value for key, value in files.items()}
    with ZipFile(archive) as bundle:
        entries = bundle.namelist()
        if len(entries) != len(expected) or set(entries) != set(expected):
            raise ValueError("Unexpected, duplicate or missing Windows ZIP entries")
        for key, source in expected.items():
            checksum = _digest(source) if isinstance(source, Path) else sha256(source).hexdigest()
            with bundle.open(key) as stream:
                if file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Windows ZIP content mismatch: {key}")


def windows_bundle(exe: Path, project: Path, version: str, *, verify_only: bool = False) -> dict:
    """Use a fresh manifest for both build and verification. Keep the old ZIP on failure."""
    if not exe.is_file() or exe.is_symlink() or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a local Windows executable and release version")
    name = f"MapleAP-v{version}-Windows-x64"
    output = exe.parent / (name + ".zip")
    with tempfile.TemporaryDirectory(prefix=".msap-bundle-", dir=exe.parent) as scratch:
        staging = Path(scratch)
        assets = staging / "assets"
        manifest = build_assets(assets, project=project)
        files = _files(exe, project, assets, manifest, version)
        archive = output if verify_only else staging / output.name
        if not verify_only:
            with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
                for key, source in sorted(files.items()):
                    target = f"{name}/{key}"
                    if isinstance(source, bytes):
                        bundle.writestr(target, source)
                    else:
                        bundle.write(source, target, compress_type=ZIP_STORED if source == exe else ZIP_DEFLATED)
        _verify(archive, name, files)
        digest = _digest(archive)
        if not verify_only:
            os.replace(archive, output)
    return {"archive": str(output), "sha256": digest, "files": len(files),
            "asset_id": manifest["id"], "assets": len(manifest["files"])}
