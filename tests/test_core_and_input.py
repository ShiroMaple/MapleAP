"""
Unit tests for Core (Config, EventBus, Context) and Input (Humanizer, DirectInput mappings).
"""

import os
import subprocess
import sys
import pytest
from src.core.config import ConfigManager
from src.core.elevation import ensure_windows_admin
from src.core.event_bus import EventBus, PlayerMovedEvent, HealthChangedEvent
from src.core.context import AppContext
from src.core.paths import (
    resolve_resource_dirs,
    resolve_resource_path,
    resolve_writable_path,
)
from src.input.humanizer import Humanizer
from src.input import create_input_controller


def test_config_manager(tmp_path):
    cfg = ConfigManager(user_path=str(tmp_path / "config_user.yaml"))
    assert cfg.get("active_profile") in ("classic_cn", "mscw", "mscw_classic", "mscw_modern")
    
    # Test switching to mscw profile
    cfg.switch_profile("mscw")
    assert cfg.get("window.title") == "MapleStory"
    assert cfg.get("keybindings.attack") == "a"
    
    # Test switching to mscw_classic profile
    cfg.switch_profile("mscw_classic")
    assert cfg.get("active_profile") == "mscw_classic"
    assert cfg.get("window.process") == "MapleStory"
    assert cfg.get("keybindings.left") == "left"
    assert cfg.get("keybindings.jump") == "alt"
    assert cfg.get("keybindings.interact") == "space"
    
    # Test switching to mscw_modern profile
    cfg.switch_profile("mscw_modern")
    assert cfg.get("active_profile") == "mscw_modern"
    assert cfg.get("window.process") == "MapleStory"
    assert cfg.get("keybindings.left") == "a"
    assert cfg.get("keybindings.right") == "d"
    assert cfg.get("keybindings.up") == "w"
    assert cfg.get("keybindings.down") == "s"
    assert cfg.get("keybindings.jump") == "space"
    assert cfg.get("keybindings.interact") == "f"
    assert cfg.get("keybindings.quest") == "j"
    assert cfg.get("keybindings.attack") == "q"
    
    # Test switching to classic_cn profile
    cfg.switch_profile("classic_cn")
    assert cfg.get("active_profile") == "classic_cn"
    assert cfg.get("window.process") == "Maplestory_Classic"
    
    # Test setting values with dot-notation
    cfg.set("custom.test_key", 12345)
    assert cfg.get("custom.test_key") == 12345
    assert cfg.get("nonexistent.key", "default_val") == "default_val"


def test_event_bus():
    bus = EventBus()
    received = []

    def on_player_moved(evt: PlayerMovedEvent):
        received.append((evt.x, evt.y))

    bus.subscribe(PlayerMovedEvent, on_player_moved)
    bus.publish(PlayerMovedEvent(x=10.5, y=20.0))

    assert len(received) == 1
    assert received[0] == (10.5, 20.0)

    # Test unsubscribe
    bus.unsubscribe(PlayerMovedEvent, on_player_moved)
    bus.publish(PlayerMovedEvent(x=30.0, y=40.0))
    assert len(received) == 1


def test_context_state():
    ctx = AppContext()
    ctx.set_player_pos(15.0, 25.0)
    assert ctx.player_pos == (15.0, 25.0)

    ctx.set_health(80.5, 45.0, 12.3)
    assert ctx.hp_percent == 80.5
    assert ctx.mp_percent == 45.0
    assert ctx.exp_percent == 12.3


def test_humanizer_timing():
    down_times = [Humanizer.get_down_time(0.05) for _ in range(50)]
    for dt in down_times:
        assert 0.03 <= dt <= 0.11

    # Check jitter
    x, y = Humanizer.jitter_coordinates(100, 200, radius=3)
    assert 97 <= x <= 103
    assert 197 <= y <= 203


def test_create_input_controller():
    controller = create_input_controller()
    assert controller is not None


def test_config_manager_profile_overrides_persist_and_isolate(tmp_path):
    user_cfg = tmp_path / "config_user.yaml"
    cfg = ConfigManager(user_path=str(user_cfg))

    cfg.switch_profile("mscw_modern", persist=True)
    cfg.save_user_overrides(
        {
            "vision.detection.confidence_threshold": 0.35,
            "keybindings.potion_hp": "1",
            "keybindings.loot": "x",
        }
    )
    assert cfg.get("vision.detection.confidence_threshold") == pytest.approx(0.35)
    assert cfg.get("keybindings.potion_hp") == "1"

    # Reload must NOT clobber profile-scoped user overrides with mscw_modern defaults
    cfg.reload()
    assert cfg.get("active_profile") == "mscw_modern"
    assert cfg.get("vision.detection.confidence_threshold") == pytest.approx(0.35)
    assert cfg.get("keybindings.potion_hp") == "1"
    assert cfg.get("keybindings.loot") == "x"

    # Switching to another profile must keep its own defaults isolated from mscw_modern overrides
    cfg.switch_profile("mscw_classic", persist=True)
    assert cfg.get("keybindings.potion_hp") != "1"
    assert cfg.get("keybindings.loot") != "x"

    # Switching back restores mscw_modern overrides seamlessly
    cfg.switch_profile("mscw_modern", persist=True)
    assert cfg.get("vision.detection.confidence_threshold") == pytest.approx(0.35)
    assert cfg.get("keybindings.potion_hp") == "1"
    assert cfg.get("keybindings.loot") == "x"


def test_frozen_portable_paths_and_bundle_fallback(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "_MEIPASS"
    portable_dir = tmp_path / "portable_release"
    (bundle_dir / "config" / "profiles").mkdir(parents=True)
    (portable_dir / "config" / "profiles").mkdir(parents=True)

    (bundle_dir / "config" / "config_default.yaml").write_text(
        "active_profile: bundled_prof\ncombat:\n  buff_scheduler:\n    cast_interval_ms: 800\n",
        encoding="utf-8",
    )
    (bundle_dir / "config" / "profiles" / "bundled_prof.yaml").write_text(
        "description: Bundled Profile\ncombat:\n  buff_scheduler:\n    cast_interval_ms: 750\n",
        encoding="utf-8",
    )
    (portable_dir / "config" / "profiles" / "ext_prof.yaml").write_text(
        "description: External Profile\ncombat:\n  buff_scheduler:\n    cast_interval_ms: 900\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(portable_dir / "MASP_Buffer.exe"))

    assert resolve_resource_path("config/config_default.yaml") == str(
        bundle_dir / "config" / "config_default.yaml"
    )
    assert resolve_writable_path("config/config_user.yaml") == str(
        portable_dir / "config" / "config_user.yaml"
    )
    prof_dirs = resolve_resource_dirs("config/profiles")
    assert prof_dirs == [
        str(portable_dir / "config" / "profiles"),
        str(bundle_dir / "config" / "profiles"),
    ]

    cfg = ConfigManager()
    assert sorted(cfg.list_profiles()) == ["bundled_prof", "ext_prof"]
    assert cfg.get("combat.buff_scheduler.cast_interval_ms") == 750

    assert cfg.switch_profile("ext_prof", persist=True) is True
    assert cfg.save_user_override("combat.buff_scheduler.cast_interval_ms", 999) is True

    # Portable user overrides must persist beside executable, never inside _MEIPASS temp dir
    assert (portable_dir / "config" / "config_user.yaml").exists()
    assert not (bundle_dir / "config" / "config_user.yaml").exists()

    cfg.reload()
    assert cfg.get("active_profile") == "ext_prof"
    assert cfg.get("combat.buff_scheduler.cast_interval_ms") == 999


def test_windows_admin_elevation_state_machine(tmp_path):
    calls = []

    def _fake_exec(exe: str, params: str, work_dir: str) -> int:
        calls.append((exe, params, work_dir))
        return 42

    # 1. Non-Windows / already admin / skip env -> no relaunch
    assert ensure_windows_admin(platform="linux", is_admin_fn=lambda: False) == "already_admin"
    assert ensure_windows_admin(platform="win32", is_admin_fn=lambda: True) == "already_admin"
    assert (
        ensure_windows_admin(
            platform="win32",
            is_admin_fn=lambda: False,
            env={"MSAP_SKIP_ELEVATION": "1"},
            shell_execute_fn=_fake_exec,
        )
        == "already_admin"
    )
    assert calls == []

    exe = tmp_path / "MASP_Buffer.exe"

    # 2. Missing admin on frozen Win32 -> relaunch via ShellExecuteW runas targeting EXE dir
    res = ensure_windows_admin(
        argv=[str(exe), "--lang", "zh_CN"],
        is_admin_fn=lambda: False,
        shell_execute_fn=_fake_exec,
        env={},
        platform="win32",
        frozen_override=True,
        executable_override=str(exe),
    )
    assert res == "relaunched"
    assert len(calls) == 1
    assert calls[0][0] == str(exe)
    assert "--lang" in calls[0][1]
    assert calls[0][2] == str(tmp_path)

    # 3. User canceled UAC (code <= 32) -> explicit denial state
    assert (
        ensure_windows_admin(
            argv=[str(exe)],
            is_admin_fn=lambda: False,
            shell_execute_fn=lambda *_: 5,
            env={},
            platform="win32",
            frozen_override=True,
            executable_override=str(exe),
        )
        == "denied_or_failed"
    )


@pytest.mark.windows
def test_native_loader_error_does_not_break_vision_import(tmp_path):
    model = tmp_path / "probe.onnx"
    model.touch()
    script = """
import sys
class BlockRuntime:
    calls = 0
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "onnxruntime":
            self.calls += 1
            raise ImportError("DLL load failed while importing onnxruntime_pybind11_state")

block = BlockRuntime()
sys.meta_path.insert(0, block)
from src.vision import OnnxYoloDetector
assert block.calls == 0
detector = OnnxYoloDetector(model_path=sys.argv[1])
assert block.calls == 1
assert detector.session is None and detector.detect(None) == []
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model)],
        cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "onnxruntime_pybind11_state" in result.stderr
    assert "Object detection is inactive" in result.stderr


def test_standalone_buff_app_imports_without_heavy_vision_deps():
    """Run in a clean child process blocking OpenCV/NumPy/ONNX/Pillow/PyAutoGUI to match trimmed EXE runtime."""
    script = """
import importlib.abc
import os
import sys

BLOCKED = {
    "cv2", "numpy", "onnxruntime", "rapidocr_onnxruntime", "mss",
    "pyautogui", "pynput", "PIL", "Pillow", "scipy", "matplotlib", "win32gui",
}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ModuleNotFoundError(f"Blocked trimmed dependency: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

import src.buff_app as buff_app
from src.combat.loader import CommandBookLoader
from src.gui.qt_compat import QApplication
from src.input.base import BaseInput

assert buff_app.APP_NAME == "MASP_Buffer"
assert buff_app.APP_AUTHOR == "SRMP"
assert buff_app.APP_VERSION == "v0.1.0"

cb = CommandBookLoader.load("resources/command_books/thief.py")
assert cb is not None and cb.name == "thief"

class _DummyInput(BaseInput):
    def key_down(self, key): pass
    def key_up(self, key): pass
    def press(self, key, down_time=None): pass
    def click(self, target, button="left"): pass
    def release_all(self): pass

app = QApplication.instance() or QApplication(sys.argv)
runner = buff_app.StandaloneBuffRunner(input_ctrl=_DummyInput(), hwnd_resolver=lambda: 0)
win = buff_app.BuffTimerMainWindow(runner=runner)
assert "MASP_Buffer v0.1.0" in win.lbl_brand.text()
assert "SRMP" in win.lbl_brand.text()
win.close()
"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Child stdout={proc.stdout}\nstderr={proc.stderr}"


def test_msap_main_admin_elevation_and_frozen_resources(tmp_path, monkeypatch):
    """Verify MSAP main entrypoint UAC behavior and frozen portable asset/cache isolation."""
    import json
    import numpy as np
    import src.main as msap_main
    from src.core.config import config
    from src.core.paths import resolve_resource_path
    from src.navigation.components import RopeRegion
    from src.navigation.routine import Routine
    from src.vision.minimap import MinimapTracker

    # 1. Administrator elevation flow on src.main.main()
    monkeypatch.setattr(sys, "argv", ["MSAP.exe"])
    monkeypatch.setattr(msap_main, "configure_app_logging", lambda *_a, **_kw: str(tmp_path / "msap.log"))
    monkeypatch.setattr(msap_main, "require_windows_admin_or_exit", lambda *_a, **_kw: 0)
    assert msap_main.main() == 0

    monkeypatch.setattr(msap_main, "require_windows_admin_or_exit", lambda *_a, **_kw: 1)
    assert msap_main.main() == 1

    # 2. Frozen portable routing, minimap map cache merge & safe rope saving
    portable_dir = tmp_path / "portable_msap"
    bundle_dir = tmp_path / "bundle_meipass"
    (bundle_dir / "assets" / "models").mkdir(parents=True)
    (bundle_dir / "assets" / "models" / "mob_yolov8n.onnx").write_bytes(b"bundle-onnx")
    (bundle_dir / "resources" / "routines").mkdir(parents=True)
    (bundle_dir / "resources" / "routines" / "demo.csv").write_text("point,10.0,20.0\n", encoding="utf-8")

    # Pre-cached map bundled inside _MEIPASS
    b_map_dir = bundle_dir / "config" / "maps" / "mscw_classic"
    b_map_dir.mkdir(parents=True)
    b_idx = {
        "version": 1,
        "maps": [
            {
                "map_id": "map_bundled_1",
                "minimap_size": [200, 150],
                "content_bounds": [2, 20, 196, 126],
                "header_sig": [1.0, 2.0],
                "inner_sig": [3.0, 4.0],
                "is_safe_zone": False,
            }
        ],
    }
    (b_map_dir / "index.json").write_text(json.dumps(b_idx), encoding="utf-8")
    (b_map_dir / "map_bundled_1.json").write_text(
        json.dumps({"map_id": "map_bundled_1", "platforms": [{"y": 100, "x1": 10, "x2": 180}]}),
        encoding="utf-8",
    )

    prev_profile = str(config.get("active_profile", "mscw_classic"))
    assert config.switch_profile("mscw_classic", persist=False) is True

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(portable_dir / "MSAP.exe"))
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)

    try:
        # Stale embedded assets are ignored, even when the separate pack is absent.
        assert resolve_resource_path("assets/models/mob_yolov8n.onnx") == os.path.normpath(
            str(portable_dir / "assets" / "models" / "mob_yolov8n.onnx")
        )
        (portable_dir / "assets" / "models").mkdir(parents=True)
        (portable_dir / "assets" / "models" / "mob_yolov8n.onnx").write_bytes(b"custom-onnx")
        assert resolve_resource_path("assets/models/mob_yolov8n.onnx") == os.path.normpath(
            str(portable_dir / "assets" / "models" / "mob_yolov8n.onnx")
        )

        # Minimap topology cache reads merged bundled + portable, writes only to portable dir
        tracker = MinimapTracker()
        idx_entries = tracker._ensure_map_index_loaded()
        assert any(e.get("map_id") == "map_bundled_1" for e in idx_entries)
        loaded_bundled = tracker._load_map_file("map_bundled_1")
        assert loaded_bundled is not None and loaded_bundled["platforms"][0]["x2"] == 180

        tracker._persist_map_entry(
            map_id="map_new_local",
            minimap_shape=(200, 150),
            content_bounds=(2, 20, 196, 126),
            hdr_sig=np.zeros((8, 32), dtype=np.float32),
            inner_sig=np.zeros((32, 32), dtype=np.float32),
            platforms=[{"y": 80, "x1": 5, "x2": 150}],
            is_safe_zone=True,
        )
        assert (portable_dir / "config" / "maps" / "mscw_classic" / "map_new_local.json").exists()
        assert not (b_map_dir / "map_new_local.json").exists()
        p_idx = json.loads((portable_dir / "config" / "maps" / "mscw_classic" / "index.json").read_text("utf-8"))
        assert {m["map_id"] for m in p_idx["maps"]} >= {"map_bundled_1", "map_new_local"}

        # Routine loaded from _MEIPASS saves `.ropes.yaml` beside portable executable instead of _MEIPASS
        routine = Routine()
        assert routine.load_csv("resources/routines/demo.csv") is True
        routine.ropes = [RopeRegion(x=42.0, y_top=20.0, y_bottom=90.0)]
        assert routine.save_ropes() is True
        assert (portable_dir / "resources" / "routines" / "demo.ropes.yaml").exists()
        assert not (bundle_dir / "resources" / "routines" / "demo.ropes.yaml").exists()
    finally:
        monkeypatch.undo()
        config.switch_profile(prev_profile, persist=False)

