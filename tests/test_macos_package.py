"""Exercise the macOS packaging recipe without building, signing, or launching an app."""

import json
from pathlib import Path
import runpy
import shutil
import sys
from types import SimpleNamespace

import pytest

from tools import build_macos_debug
from src.core import paths
from src.core.asset_pack import check_installation, digest

ROOT = Path(__file__).resolve().parents[1]


def _pack(root):
    data = root / "library/index.json"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"{}")
    files = {"library/index.json": digest(data.read_bytes())}
    identifier = digest(json.dumps(files, sort_keys=True).encode())[:16]
    (root / "manifest.json").write_text(json.dumps({"version": 1, "id": identifier, "files": files}))
    return identifier


def test_debug_spec_embeds_only_verified_release_assets_before_signing(tmp_path, monkeypatch):
    import PyInstaller.utils.hooks as hooks

    # Execute only the recipe. Leave PyInstaller's build steps and codesign out.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(hooks, "collect_submodules", lambda name: [name])
    monkeypatch.setenv("MSAP_DEBUG_BUILD_NUMBER", "1")
    recipe = runpy.run_path(
        str(ROOT / "tools/macos_debug.spec"),
        init_globals={
            "SPECPATH": str(ROOT / "tools"),
            "Analysis": lambda _, **kw: SimpleNamespace(pure=[], scripts=[], binaries=[], **kw),
            **dict.fromkeys(("PYZ", "EXE", "COLLECT", "BUNDLE"), lambda *a, **kw: None),
        },
    )
    bundle = tmp_path / "Test.app"
    resources = bundle / "Contents/Resources"
    for source, dest in recipe["analysis"].datas:
        assert Path(source).is_file()
        name = resources / dest / Path(source).name
        name.parent.mkdir(parents=True, exist_ok=True)
        name.touch()

    assert not (resources / "assets").exists()
    assert (resources / "config/profiles/classic_cn.yaml").is_file()
    assert (resources / "config/profiles/mscw.yaml").is_file()
    assert (resources / "config/profiles/mscw_classic/loadouts.yaml").is_file()
    assert not (resources / "config/profiles/mscw_classic.yaml").exists()
    assert not (resources / "config/profiles/mscw_modern.yaml").exists()
    assert (resources / "resources/routines/sample.csv").is_file()
    assert (resources / "resources/command_books/default.py").is_file()

    calls = []
    monkeypatch.setattr(build_macos_debug, "_verify_identity", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="asset pack"):
        build_macos_debug.verify_bundle(bundle, "pinned")
    calls.clear()
    source = tmp_path / "export/assets"
    _pack(source)
    (source / "private.png").write_bytes(b"private")
    build_macos_debug.embed_assets(bundle, source.parent)
    assert not (resources / "assets/private.png").exists()
    build_macos_debug.verify_bundle(bundle, "pinned")
    assert calls == [(bundle, "pinned")]

    for leak in ("assets/models/mob_yolov8n.onnx", "assets/templates/one.png",
                 "config/maps/private.json", "config/patrol_preferences.json"):
        name = resources / leak
        name.parent.mkdir(parents=True, exist_ok=True)
        name.touch()
        with pytest.raises(RuntimeError):
            build_macos_debug.verify_bundle(bundle, "pinned")
        name.unlink()

    index = resources / "assets/library/index.json"
    index.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="library/index"):
        build_macos_debug.verify_bundle(bundle, "pinned")
    index.write_bytes(b"{}")
    (resources / "config/profiles/classic_cn.yaml").unlink()
    with pytest.raises(RuntimeError):
        build_macos_debug.verify_bundle(bundle, "pinned")


def test_replacing_signed_legacy_app_checks_new_resources_before_swap(tmp_path, monkeypatch):
    old = tmp_path / "Old.app"
    old.mkdir()
    (old / "old.txt").touch()
    identities = []
    monkeypatch.setattr(build_macos_debug, "APP", old)
    monkeypatch.setattr(build_macos_debug, "OUTPUT", tmp_path)
    monkeypatch.setattr(build_macos_debug, "ensure_app_is_closed", lambda: None)
    monkeypatch.setattr(build_macos_debug, "_verify_identity", lambda app, key: identities.append(app))
    monkeypatch.setattr(build_macos_debug, "sign_bundle", lambda *args: None)

    def simulate_packager(args, **kwargs):
        candidate = Path(args[args.index("--distpath") + 1]) / old.name
        (candidate / "Contents/Resources").mkdir(parents=True)

    monkeypatch.setattr(build_macos_debug.subprocess, "run", simulate_packager)
    with pytest.raises(RuntimeError):
        build_macos_debug.build("17", "pinned")
    assert identities[0] == old and len(identities) == 2
    assert identities[1] != old
    assert (old / "old.txt").is_file()


def test_translocated_bundle_uses_its_pack_without_overwriting_legacy_data(tmp_path, monkeypatch):
    app = tmp_path / "AppTranslocation/token/d/MSAP Debug.app"
    assets = app / "Contents/Resources/assets"
    legacy = tmp_path / "support/assets"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(app / "Contents/MacOS/MSAP Debug"))
    monkeypatch.setenv("MSAP_MAC_APP_SUPPORT_DIR", str(legacy.parent))
    monkeypatch.delenv("MSAP_ASSETS_DIR", raising=False)
    pack_id = _pack(assets)
    assert check_installation() == pack_id
    assert not legacy.exists()
    legacy.mkdir(parents=True)
    (legacy / "keep").write_text("private")
    (app.parent / "assets").mkdir()
    assert Path(paths.get_assets_root()) == assets
    assert check_installation() == pack_id
    assert paths.asset_path("assets/library/index.json") == assets / "library/index.json"
    assert (legacy / "keep").read_text() == "private"
    monkeypatch.setenv("MSAP_ASSETS_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        check_installation()
    monkeypatch.delenv("MSAP_ASSETS_DIR")
    assets.rename(assets.with_name("old"))
    assert Path(paths.get_assets_root()) == app.parent / "assets"
    (app.parent / "assets").rmdir()
    assert Path(paths.get_assets_root()) == legacy


def test_isolated_check_cannot_use_caller_assets_or_replace_old_app_on_failure(tmp_path, monkeypatch):
    old = tmp_path / "Old.app"
    old.mkdir()
    (old / "original").touch()
    monkeypatch.setattr(build_macos_debug, "APP", old)
    monkeypatch.setattr(build_macos_debug, "OUTPUT", tmp_path)
    monkeypatch.setattr(build_macos_debug, "ensure_app_is_closed", lambda: None)
    monkeypatch.setattr(build_macos_debug, "_verify_identity", lambda *args: None)
    monkeypatch.setattr(build_macos_debug, "embed_assets", lambda app, _: _pack(app / "Contents/Resources/assets"))
    def sign(candidate, _):
        assert (candidate / "Contents/Resources/assets/manifest.json").is_file()
        (candidate / "signed").touch()

    def copy_app(cmd, src, dst):
        assert cmd == "/usr/bin/ditto" and (src / "signed").is_file()
        shutil.copytree(src, dst)

    monkeypatch.setattr(build_macos_debug, "sign_bundle", sign)
    monkeypatch.setattr(build_macos_debug, "verify_bundle", lambda *_: None)
    monkeypatch.setattr(build_macos_debug, "run", copy_app)
    monkeypatch.setenv("MSAP_ASSETS_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("MSAP_MAC_APP_SUPPORT_DIR", str(tmp_path / "support"))

    def simulate(args, **kw):
        if "--distpath" in args:
            (Path(args[args.index("--distpath")+1]) / old.name).mkdir()
            return
        assert args[1:] == ["--check-desktop", "mscw_classic"]
        assert "MSAP_ASSETS_DIR" not in kw["env"] and "MSAP_MAC_APP_SUPPORT_DIR" not in kw["env"]
        assert kw["env"]["MSAP_OFFLINE_DIAGNOSTICS"] == "1"
        assert not any(Path(kw["env"]["HOME"]).iterdir())
        assert (args[0].parents[2] / "Contents/Resources/assets/manifest.json").is_file()
        assert not (args[0].parents[3] / "assets").exists()
        return SimpleNamespace(returncode=1, stdout="no loadouts")

    monkeypatch.setattr(build_macos_debug.subprocess, "run", simulate)
    with pytest.raises(RuntimeError, match="no loadouts"):
        build_macos_debug.build("17", "pinned")
    assert (old / "original").exists()
