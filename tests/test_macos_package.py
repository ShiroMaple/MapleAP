"""Exercise the macOS packaging recipe without building, signing, or launching an app."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from tools import build_macos_debug

ROOT = Path(__file__).resolve().parents[1]


def test_debug_spec_verifies_offline_and_rejects_game_assets(tmp_path, monkeypatch):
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
