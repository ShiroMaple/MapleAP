"""Portable release boundaries, run without building an EXE or writing to release/."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

from src.core.asset_pack import digest
from tools import _windows_bundle as bundle, build_msap


@pytest.fixture
def sources(tmp_path, monkeypatch):
    project = tmp_path / "project"
    out = tmp_path / "便携 目录"
    project.mkdir()
    out.mkdir()
    exe = out / "MSAP.exe"
    exe.write_bytes(b"verified executable")
    (project / "V019_INTEGRATION.md").write_text("完整包\n", encoding="utf8")
    (project / "VERSION_PARITY.md").write_text("[功能](src/layout.py)\n", encoding="utf8")
    (project / "EFFICIENCY.md").write_text("经验与收支\n", encoding="utf8")
    (project / "TEMPLATE_MANAGER.md").write_text("templates", encoding="utf8")
    (project / "MONSTER_EVIDENCE.md").write_text("[清单](config/profiles/test/file.json)", encoding="utf8")
    for path in ("config/appearance.json", "assets/private.png", "logs/msap.log", "build/trial.jsonl"):
        p = out / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"private")
    def stage(root, *, project):
        data = root / "library/index.json"
        data.parent.mkdir(parents=True)
        data.write_bytes(b"{}")
        manifest = {"version": 1, "id": "test", "files": {"library/index.json": digest(b"{}")}}
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
        (root / "unlisted.png").write_bytes(b"private")
        return manifest
    monkeypatch.setattr(bundle, "build_assets", stage)
    return exe, project, "1.2.3"


def test_complete_zip_contains_only_current_outputs(sources):
    exe, project, version = sources
    info = bundle.windows_bundle(*sources)
    path = Path(info["archive"])
    assert path.name == "MapleAP-v1.2.3-Windows-x64.zip"
    assert info["assets"] == 1 and info["sha256"] == digest(path.read_bytes())
    prefix = path.stem + "/"
    with ZipFile(path) as zip_file:
        assert {item.removeprefix(prefix) for item in zip_file.namelist()} == {
            "MSAP.exe", "Open-Classic-CN.cmd", "Open-MSCW-Classic.cmd", "Open-MSCW-Modern.cmd",
            "使用说明.md", "TEMPLATE_MANAGER.md", "MONSTER_EVIDENCE.md", "EFFICIENCY.md", "VERSION_PARITY.md",
            "assets/manifest.json", "assets/library/index.json",
        }
        assert all(name.startswith(prefix) for name in zip_file.namelist())
        assert all(b"private" not in zip_file.read(name) for name in zip_file.namelist())
        for cmd, client in (("Open-Classic-CN.cmd", "classic_cn"),
                            ("Open-MSCW-Classic.cmd", "mscw_classic"),
                            ("Open-MSCW-Modern.cmd", "mscw_modern")):
            lines = zip_file.read(prefix + cmd).decode("ascii").splitlines()
            assert lines == ["@echo off", 'cd /d "%~dp0"', f'start "" "%~dp0MSAP.exe" --profile {client}']
        assert zip_file.read(prefix + "使用说明.md").decode("utf8") == "完整包\n"
        assert zip_file.read(prefix + "VERSION_PARITY.md").decode("utf8") == "功能\n"
        assert zip_file.read(prefix + "EFFICIENCY.md").decode("utf8") == "经验与收支\n"
        assert b"config/profiles/" not in zip_file.read(prefix + "MONSTER_EVIDENCE.md")
        assert zip_file.read(prefix + "MSAP.exe") == exe.read_bytes()
        assert zip_file.read(prefix + "assets/library/index.json") == b"{}"
    assert bundle.windows_bundle(*sources, verify_only=True) == info
    assert (exe.parent / "assets/private.png").read_bytes() == b"private"


@pytest.mark.parametrize("old_title", ["# MapleAP", "# MapleAP V0.1.0"])
def test_guide_version_comes_from_package_without_rewriting_history(sources, old_title):
    exe, project, version = sources
    guide = project / "V019_INTEGRATION.md"
    guide.write_text(old_title + " · Windows x64 使用说明\nV0.1.0 旧版变更\n", encoding="utf8")
    path = Path(bundle.windows_bundle(*sources)["archive"])
    with ZipFile(path) as archive:
        text = archive.read(path.stem + "/使用说明.md").decode("utf8")
        assert text == f"# MapleAP V{version} · Windows x64 使用说明\nV0.1.0 旧版变更\n"
    assert guide.read_text("utf8").split(" · ")[0] == old_title


def test_failed_rebuild_preserves_the_previous_zip(sources, monkeypatch):
    info = bundle.windows_bundle(*sources)
    path = Path(info["archive"])
    sources[0].write_bytes(b"new program")
    with pytest.raises(ValueError, match="mismatch"):
        bundle.windows_bundle(*sources, verify_only=True)
    monkeypatch.setattr(bundle, "_verify", lambda *_: (_ for _ in ()).throw(ValueError("bad staging")))
    with pytest.raises(ValueError, match="bad staging"):
        bundle.windows_bundle(*sources)
    assert digest(path.read_bytes()) == info["sha256"]
    assert not list(path.parent.glob(".msap-bundle-*"))


def test_foreign_files_and_invalid_names_are_rejected(sources):
    path = Path(bundle.windows_bundle(*sources)["archive"])
    with ZipFile(path, "a") as archive:
        archive.writestr("logs/other.txt", b"unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        bundle.windows_bundle(*sources, verify_only=True)
    with pytest.raises(ValueError, match="release version"):
        bundle.windows_bundle(*sources[:2], "../invalid")


@pytest.mark.parametrize("options,expected", [
    ([], ["build", "zip"]),
    (["--no-clean"], ["reuse", "zip"]),
    (["--verify-only"], ["check", "check-zip"]),
    (["--bundle-only"], ["check", "zip"]),
    (["--exe-only"], ["build"]),
    (["--verify-only", "--exe-only"], ["check"]),
])
def test_default_build_makes_one_zip(monkeypatch, options, expected):
    calls = []
    monkeypatch.setattr(sys, "argv", ["build_msap.py", *options])
    monkeypatch.setattr(build_msap, "build_exe", lambda clean: calls.append("build" if clean else "reuse"))
    monkeypatch.setattr(build_msap, "verify_packaged_exe", lambda *_: calls.append("check"))
    monkeypatch.setattr(bundle, "windows_bundle",
                        lambda *_, verify_only: calls.append("check-zip" if verify_only else "zip"))
    assert build_msap.main() == 0
    assert calls == expected
