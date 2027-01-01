"""End-to-end desktop preparation, no capture and no key injection."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.core.asset_pack import check_installation
from src.core.character_registry import character_draft
from src.core.config import config
from src.core.game_profiles import apply_layout
from src.core.template_library import TemplateLibrary
from src.decision import v09
from src.gui.app import Desktop
from src.gui.patrol_state import Round
from src.gui.patrol_window import PatrolWindow
from src.vision.mob_templates import TemplateProbe, with_candidate_templates
from src.vision.player_identity import PlayerIdentity
from tools.build_assets import build_assets


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_config", deepcopy(config.raw))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.delenv("MSAP_ASSETS_DIR", raising=False)
    return tmp_path


def test_switch_between_two_clients_and_real_layouts(qapp, isolated, monkeypatch):
    from src.gui import patrol_preferences
    from src.gui import patrol_tools
    monkeypatch.setattr(patrol_preferences, "get_runtime_root", lambda: str(isolated))
    settings = patrol_tools.QtCore.QSettings(str(isolated / "gui.ini"), patrol_tools.QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr(patrol_tools.QtCore, "QSettings", lambda: settings)
    assert config.switch_profile("mscw")
    desktop = Desktop(remember=True)
    try:
        classic = desktop.window
        assert classic.profile_box.count() == classic.layout_box.count() == 2
        assert classic.panel.select_job("assassin")
        classic.panel.spin_hp.setValue(63)
        classic.panel.radio_read_only.setChecked(True)
        classic.layout_box.setCurrentIndex(1)
        classic._switch_layout()
        qapp.processEvents()
        modern = desktop.window
        assert modern.profile == "mscw_modern"
        assert modern.panel.select_job("assassin")
        assert modern.panel.spin_hp.value() == 63
        assert modern.panel.radio_execute.isChecked() and modern.plan is None
        for job, attack in (("assassin", "jump+q"), ("magician", "q")):
            assert modern.panel.select_job(job)
            assert Round.prepare(modern.profile, modern.panel.arguments()).trigger == attack
        desktop.select("classic_cn")
        cn = desktop.window
        assert cn.layout_box.isVisible() and cn.layout_box.count() == 2
        assert cn.layout_box.currentData() == "classic" and cn.capture.isEnabled()
        # Offscreen desktops have a populated form but no authorized entry.
        assert not cn._available and not cn.run.isEnabled() and cn.panel.isVisible()
        assert cn.panel.select_job("assassin") and cn.panel.spin_hp.value() == 50
        assert cn.classic.attack_key.key_name == "a"
        cn.layout_box.setCurrentIndex(cn.layout_box.findData("modern"))
        cn._switch_layout()
        assert cn.profile == "classic_cn" and cn.classic.attack_key.key_name == "q"
        assert cn.panel.spin_hp.value() == 50
        assert cn.mode_switch.isVisible() and cn.panel.radio_read_only.isChecked()
        assert not cn.panel.radio_execute.isEnabled()
        cn.profile_box.setCurrentIndex(0)
        cn._switch()
        qapp.processEvents()
        assert desktop.window.profile == "mscw_modern"
        desktop.select("mscw_classic")
        assert desktop.window.panel.select_job("assassin")
        assert Round.prepare("mscw_classic", desktop.window.panel.arguments()).trigger == "jump+a"
    finally:
        desktop.window.close()


def test_layout_errors_never_fall_back_to_classic(isolated):
    location = isolated / "config/profiles/mscw.yaml"
    layer = isolated / "config/layouts/mscw/modern.yaml"
    layer.parent.mkdir(parents=True)
    data = yaml.safe_load(Path("config/layouts/mscw/modern.yaml").read_text())
    profile = config.profile_data("mscw")
    for bad in (dict(attack="a"), dict(attack="f7"), dict(attack="f8"), dict(left=None)):
        edited = deepcopy(data)
        edited["keybindings"].update(bad)
        layer.write_text(yaml.safe_dump(edited))
        with pytest.raises(ValueError):
            apply_layout(profile, "mscw_modern", location)
    assert not config.switch_profile("missing-layout")


def test_drafts_do_not_autocalibrate_or_cross_clients(isolated):
    cn = config.profile_data("classic_cn")
    identity = PlayerIdentity("飞侠", "Alice甲", "thief")
    assert character_draft("classic_cn", identity, cn, root=isolated) == {
        "attack": "a", "jump": "alt", "potion_hp": "shift", "potion_mp": "end"}
    with pytest.raises(ValueError):
        character_draft("classic_cn", identity, cn, bindings={"attack": "F7"}, root=isolated)
    assert character_draft("mscw", identity, cn, root=isolated) is None
    with pytest.raises(ValueError):
        character_draft("classic_cn", identity, cn, bindings={"jump": "ctrl", "attack": "ctrl"}, root=isolated)
    assert character_draft("classic_cn", PlayerIdentity("飞侠", "../bad", "thief"), cn, root=isolated) is None
    drafts = list((isolated / "config/characters").glob("*.json"))
    assert len(drafts) == 1 and "pending" in drafts[0].read_text()
    assert "Alice" not in drafts[0].name


def test_standalone_assets_runtime_and_local_candidate(isolated, monkeypatch):
    assets = isolated / "assets"
    manifest = build_assets(assets)
    assert not any("maps/" in key or "draft" in key for key in manifest["files"])
    monkeypatch.setenv("MSAP_ASSETS_DIR", str(assets))
    assert check_installation() == manifest["id"]
    library = TemplateLibrary(user_root=isolated / "user")
    rows = library.entries("mscw")
    assert sum(r["status"] == "verified" and r["kind"] == "monster" for r in rows) == 16
    assert sum(r["status"] == "candidate" for r in rows) == 42
    cn = library.entries("classic_cn")
    assert {r["id"]: len(r["poses"]) for r in cn if r["status"] != "disabled"} == {
        "red_snail": 2, "blue_snail": 2, "slime": 3}
    objects = {p["sha256"]: p["path"] for row in rows for p in row["poses"]}
    for row in cn:
        if row["status"] != "disabled":
            assert row["status"] == "verified" and row["evidence"]
            assert all(objects[p["sha256"]] == p["path"] for p in row["poses"])
    base = config.profile_data("mscw_modern")
    detect = base["vision"]["detection"]
    assert len(v09.drop_templates(v09.settings(base))) == 5
    # A unique local pose must go all the way from the editor API to the live matcher.
    sprite = np.zeros((20, 32, 4), np.uint8)
    sprite[2:16, 4:22] = (70, 50, 220, 255)
    sprite[10:17, 10:16] = (230, 10, 5, 255)
    library.add_pose("mscw", "monster", "qa_mob", "Sample", cv2.imencode(".png", sprite)[1].tobytes())
    strict = TemplateProbe.from_library(detect, library)
    assert len(strict.poses) == 210 and not strict.candidate_species
    assert "duskmander" in strict.strict_species and "duskmander" in strict.rotating_species
    all_cfg = with_candidate_templates(base)["vision"]["detection"]
    all_probe = TemplateProbe.from_library(all_cfg, library)
    assert "qa_mob" in all_probe.candidate_species and len(all_probe.poses) > 1100
    canvas = np.zeros((100, 130, 3), np.uint8)
    canvas[40:60, 50:82] = sprite[:, :, :3]
    hits, _ = all_probe.match_poses(canvas, [p for p in all_probe.poses if p[0] == "qa_mob"],
                                    all_probe.settings["min_fraction"])
    assert hits and hits[0]["score"] > 0.99
    library.set_status("mscw", "monster", "qa_mob", "verified", evidence="offline QA sample")
    assert "qa_mob" in TemplateProbe.from_library(detect, library).strict_species
    assert check_installation() == manifest["id"]
    (assets / "library/index.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        check_installation()


def test_empty_install_allows_template_editor_but_no_patrol(qapp, isolated, monkeypatch):
    from src.gui.qt_compat import QtCore

    monkeypatch.setenv("MSAP_ASSETS_DIR", str(isolated / "missing"))
    window = PatrolWindow("mscw_classic")
    try:
        assert window._asset_error and not window.run.isEnabled() and window.templates.isEnabled()
        window.show()
        for _ in range(2):
            window.templates.click()
            qapp.processEvents()
            assert not window._manager.entries
            window._manager.close_button.click()
            qapp.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            assert window._manager is None and window.isVisible()
            assert not window.transport.busy
    finally:
        window.close()
