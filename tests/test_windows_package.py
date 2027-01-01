"""Verification tests for Windows PyInstaller packaging and GitHub Actions workflow."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest
import yaml

from src.version import __version__
from tools import _build_common, build_msap
from tools._desktop_package import verify_desktop_data

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "windows-msap.yml"


def _parse_spec_call(spec_text: str, target_name: str) -> ast.Call:
    tree = ast.parse(spec_text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == target_name and isinstance(node.value, ast.Call):
                    return node.value
    raise AssertionError(f"Assignment '{target_name} = ...()' not found in generated spec")


def _literal_kw(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            return ast.literal_eval(kw.value)
    raise AssertionError(f"Keyword '{name}' missing in spec call")


def _read_pe_header_info(exe_path: Path) -> tuple[int, int, int]:
    """Return (machine, optional_magic, subsystem) from a PE executable header."""
    with exe_path.open("rb") as f:
        header = f.read(4096)
    assert header[:2] == b"MZ", f"Invalid MZ signature in {exe_path}"
    pe_offset = struct.unpack_from("<I", header, 0x3C)[0]
    assert header[pe_offset : pe_offset + 4] == b"PE\x00\x00", f"Invalid PE signature in {exe_path}"
    machine = struct.unpack_from("<H", header, pe_offset + 4)[0]
    opt_offset = pe_offset + 24
    opt_magic = struct.unpack_from("<H", header, opt_offset)[0]
    subsystem = struct.unpack_from("<H", header, opt_offset + 68)[0]
    return machine, opt_magic, subsystem


def test_msap_datas_keep_game_assets_external():
    datas = build_msap._collect_msap_datas()
    files = {f"{dest}/{Path(src).name}".replace("\\", "/").lower() for src, dest in datas}
    assert all(Path(src).is_file() for src, _ in datas)
    verify_desktop_data(files, ROOT)
    assert not any(entry.startswith(("assets/", "config/maps/")) for entry in files)
    assert not any(entry.endswith(("config_user.yaml", ".pyc", ".tmp")) for entry in files)
    assert {"tools/patrol_bounds.html", "tools/paired_editor.html"}.isdisjoint(files)
    assert {"config/profiles/classic_cn.yaml", "config/profiles/mscw.yaml"} <= files
    assert {"config/profiles/mscw_classic.yaml", "config/profiles/mscw_modern.yaml"}.isdisjoint(files)
    assert {"resources/command_books/default.py", "resources/routines/sample.csv"} <= files
    assert "rapidocr_onnxruntime/config.yaml" in files
    assert any(entry.startswith("rapidocr_onnxruntime/models/") and entry.endswith(".onnx") for entry in files)
    default_path = next(Path(src) for src, dest in datas if dest == "config" and src.endswith("config_default.yaml"))
    defaults = yaml.safe_load(default_path.read_text(encoding="utf8"))
    assert defaults["active_profile"] == defaults["desktop_profile"]


def test_msap_required_data_keeps_configs_without_game_files():
    required = set(build_msap.get_required_data_substrings())
    assert not any(item.startswith(("assets/", "config/maps/")) for item in required)
    assert {"config/profiles/classic_cn.yaml", "config/profiles/mscw.yaml"} <= required
    assert "rapidocr_onnxruntime/config.yaml" in required
    assert {"config/profiles/mscw_classic/loadouts.yaml",
            "config/profiles/mscw_classic/jobs/assassin.yaml",
            "config/profiles/mscw_classic/characters/shiftgolf.yaml"} <= required
    if (ROOT / "config/layouts/mscw").exists():
        assert "config/layouts/mscw/modern.yaml" in required


def test_windows_verifier_checks_actual_toc(monkeypatch):
    import PyInstaller.archive.readers as readers

    files = {f"{dest}/{Path(src).name}" for src, dest in build_msap._collect_msap_datas()}
    files.update(build_msap.CPP_RUNTIME)
    monkeypatch.setattr(build_msap, "inspect_pe_executable", lambda **kwargs: {"ok": True})
    # This synthetic TOC has no PE bytes. Runtime validation is exercised separately
    # in test_msvc_runtime and by the actual built EXE below.
    monkeypatch.setattr(build_msap, "verify_runtime", lambda _: "test-only")
    monkeypatch.setattr(readers, "CArchiveReader", lambda _: type("CArchive", (), {"toc": files}))
    result = build_msap.verify_packaged_exe()
    assert result["ok"] and result["vc_runtime"] == "test-only"
    for forbidden in (r"ASSETS\models\mob_yolov8n.onnx", "assets/templates/one.png", "config/config_user.yaml",
                      "config/maps/home.json", "config/patrol_preferences.json"):
        files.add(forbidden)
        with pytest.raises(RuntimeError):
            build_msap.verify_packaged_exe()
        files.remove(forbidden)


def test_msap_spec_hiddenimports_excludes_and_flags(tmp_path):
    spec_path = tmp_path / "MSAP.spec"
    build_msap.write_spec_file(str(spec_path))
    spec_text = spec_path.read_text(encoding="utf-8")

    analysis = _parse_spec_call(spec_text, "a")
    exe = _parse_spec_call(spec_text, "exe")

    hiddenimports = set(_literal_kw(analysis, "hiddenimports"))
    excludes = set(_literal_kw(analysis, "excludes"))

    assert "tools.trial_v127" in hiddenimports
    assert {"tools.manual_review", "src.core.manual_recording"} <= hiddenimports
    assert {"src.telemetry.runtime", "src.telemetry.effectiveness", "src.core.load_budget",
            "src.decision.player_evidence"} <= hiddenimports
    assert {"mcp", "tools.mapleap_mcp", "src.telemetry.reader", "tools.replay_patrol",
            "src.replay.pixels", "src.replay.compare", "src.replay.records", "src.replay.suite"} <= excludes
    assert not hiddenimports.intersection(excludes)
    assert {"src.replay.review_source", "src.replay.run_review", "src.replay.incidents",
            "src.gui.patrol_review", "src.gui.patrol_evidence"} <= hiddenimports
    assert {"src.earnings.activity", "src.earnings.session", "src.earnings.offline",
            "src.earnings.wallet", "src.gui.patrol_efficiency_history", "src.replay.verdicts"} <= hiddenimports
    assert {"tools.trial_v15", "tools.patrol_worker", "tools.patrol_annotation",
            "tools.patrol_platform", "tools.patrol_winpipe", "tools.patrol_assist"} <= hiddenimports
    assert "win32ui" not in hiddenimports
    assert build_msap.APP_VERSION == __version__
    assert build_msap.APP_VERSION_TUPLE == (*map(int, __version__.split(".")), 0)
    assert "benchmarks.mobs.v11.protocol" in hiddenimports
    assert "rapidocr_onnxruntime" in hiddenimports
    assert any(mod.startswith("onnxruntime.capi") for mod in hiddenimports)
    assert not any(mod.startswith("onnxruntime.transformers") for mod in hiddenimports)
    assert not any(mod.startswith("onnxruntime.quantization") for mod in hiddenimports)
    for win_mod in ("win32api", "win32con", "win32gui", "win32process", "pywintypes"):
        assert win_mod in hiddenimports

    required_runtime_pkgs = {
        "cv2",
        "numpy",
        "onnxruntime",
        "rapidocr_onnxruntime",
        "pyclipper",
        "shapely",
        "mss",
        "pyautogui",
        "pynput",
        "PIL",
        "yaml",
        "pywin32",
        "PyQt6",
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
        "unittest",
        "src",
        "tools",
        "benchmarks",
    }
    assert excludes.isdisjoint(required_runtime_pkgs)
    assert excludes == set(build_msap.MAIN_EXCLUDES)

    assert _literal_kw(exe, "name") == "MSAP"
    assert _literal_kw(exe, "uac_admin") is True
    assert _literal_kw(exe, "console") is False
    assert _literal_kw(exe, "upx") is False

    for req_mod in ("src.decision.single_platform", "tools.trial_v127", "benchmarks.mobs.v11.protocol"):
        assert req_mod in build_msap.REQUIRED_MODULES


def test_inspect_pe_executable_checks_uac_xml_element(tmp_path, monkeypatch):
    import PyInstaller.archive.readers as readers

    class _FakePyz:
        toc = {"src.decision.single_platform": 0, "tools.trial_v127": 0, "benchmarks.mobs.v11.protocol": 0}

    class _FakeCArchive:
        def __init__(self, _path):
            self.toc = {
                "PYZ.pyz": 0,
                "config/profiles/mscw_classic/v10.yaml": 0,
            }

        def open_embedded_archive(self, _name):
            return _FakePyz()

    monkeypatch.setattr(readers, "CArchiveReader", _FakeCArchive)

    ver_bytes = b"".join(s.encode("utf-16le") for s in ("MSAP", "SRMP", "v0.1.0"))
    fake_exe = tmp_path / "MSAP.exe"
    fake_exe.write_bytes(ver_bytes + b" requireAdministrator ")
    with pytest.raises(RuntimeError, match="requireAdministrator"):
        _build_common.inspect_pe_executable(
            str(fake_exe),
            app_name="MSAP",
            app_author="SRMP",
            app_version="0.1.0",
        )

    fake_exe.write_bytes(
        ver_bytes + b'<requestedExecutionLevel uiAccess="false" level="requireAdministrator"></requestedExecutionLevel>'
    )
    summary = _build_common.inspect_pe_executable(
        str(fake_exe),
        app_name="MSAP",
        app_author="SRMP",
        app_version="0.1.0",
        required_modules=("src.decision.single_platform", "tools.trial_v127", "benchmarks.mobs.v11.protocol"),
        required_data_substrings=("config/profiles/mscw_classic/v10.yaml",),
    )
    assert summary["has_uac_manifest"] is True
    assert summary["has_version_strings"] is True


def test_windows_workflow_contract():
    assert WORKFLOW_PATH.is_file(), f"Missing workflow: {WORKFLOW_PATH}"
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))

    triggers = data.get("on") if "on" in data else data.get(True)
    assert isinstance(triggers, dict)
    assert "workflow_dispatch" in triggers
    assert "codex/single-platform" in triggers["push"]["branches"]

    assert data["permissions"] == {"contents": "read"}

    jobs = data["jobs"]
    assert set(jobs) == {"read-only-observer", "build-windows-msap"}
    observer = jobs["read-only-observer"]
    assert observer["runs-on"] == "windows-latest"
    mcp_commands = "\n".join(str(s.get("run", "")) for s in observer["steps"])
    assert all(item in mcp_commands for item in (
        "requirements-mcp.txt", "tests/test_mcp_stdio.py", "tests/test_effectiveness.py",
        "tools/build_mapleap_mcp.py"))
    assert "requirements.txt" not in mcp_commands
    mcp_upload = next(s for s in observer["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    assert mcp_upload["with"]["path"] == "release/MapleAP-MCP.exe"
    assert mcp_upload["with"]["if-no-files-found"] == "error"
    job = jobs["build-windows-msap"]
    assert job["runs-on"] == "windows-latest"

    steps = job["steps"]
    setup_py = next(s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python@"))
    assert str(setup_py["with"]["python-version"]) == "3.12"
    assert setup_py["with"]["architecture"] == "x64"

    all_runs = "\n".join(str(s.get("run", "")) for s in steps)
    assert "requirements.txt" in all_runs
    assert "rapidocr-onnxruntime" in all_runs
    assert "pyinstaller" in all_runs.lower()
    assert "pip check" in all_runs
    assert "tools/build_msap.py" in all_runs
    assert "tests/test_windows_package.py" in all_runs

    upload = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload["with"]["path"] == "release/MapleAP-v*-Windows-x64.zip"
    assert "tests/test_windows_bundle.py" in all_runs and "--verify-only" in all_runs
    assert "tests/test_classic_console_v191.py" in all_runs
    assert "tests/test_replay_pixels.py" in all_runs and "tests/test_supply_confirmation.py" in all_runs
    assert "tests/test_player_evidence.py" in all_runs and "requirements-mcp.txt" not in all_runs
    assert upload["with"]["if-no-files-found"] == "error"


@pytest.mark.windows
def test_built_msap_exe_contents_and_headless_diagnostics(tmp_path):
    exe_path = Path(build_msap.EXE_OUTPUT_PATH)
    if not exe_path.is_file():
        if os.environ.get("MSAP_VERIFY_EXE") == "1":
            pytest.fail(f"Expected built executable not found: {exe_path}")
        pytest.skip(f"Built executable not present locally: {exe_path}")

    # PE32+ x64 Windows GUI executable
    machine, opt_magic, subsystem = _read_pe_header_info(exe_path)
    assert machine == 0x8664, f"Expected x64 PE machine 0x8664, got {hex(machine)}"
    assert opt_magic == 0x020B, f"Expected PE32+ optional header 0x020B, got {hex(opt_magic)}"
    assert subsystem == 2, f"Expected WINDOWS_GUI subsystem 2, got {subsystem}"

    summary = build_msap.verify_packaged_exe(str(exe_path))
    assert summary["has_uac_manifest"] is True
    assert summary["has_version_strings"] is True
    assert summary["vc_runtime"]

    from PyInstaller.archive.readers import CArchiveReader

    carch = CArchiveReader(str(exe_path))
    toc_norm = {k.replace("\\", "/").lower() for k in carch.toc.keys()}
    pyz = carch.open_embedded_archive("PYZ.pyz")
    pyz_lower = {k.lower() for k in pyz.toc.keys()}
    for excluded in ("mcp", "tools.mapleap_mcp", "src.telemetry.reader", "tools.replay_patrol",
                     "src.replay.pixels", "src.replay.compare", "src.replay.records", "src.replay.suite"):
        assert not any(mod == excluded or mod.startswith(excluded + ".") for mod in pyz_lower)
    assert {"src.replay.review_source", "src.replay.run_review", "src.replay.incidents",
            "src.gui.patrol_review", "src.gui.patrol_evidence"} <= pyz_lower

    for mod in ("src.decision.single_platform", "tools.trial_v127", "benchmarks.mobs.v11.protocol"):
        assert mod in pyz_lower or any(k.startswith(mod + ".") for k in pyz_lower), f"Missing PYZ module: {mod}"

    verify_desktop_data(toc_norm, ROOT)
    assert not any(p.startswith(("assets/", "config/maps/")) or p == "config/config_user.yaml" for p in toc_norm)
    assert set(build_msap.CPP_RUNTIME) <= toc_norm
    default_key = next(k for k in carch.toc if k.replace("\\", "/") == "config/config_default.yaml")
    defaults = yaml.safe_load(carch.extract(default_key))
    assert defaults["active_profile"] == defaults["desktop_profile"]
    run_dir = tmp_path / "portable 中文"
    run_dir.mkdir()
    copied_exe = run_dir / "MSAP.exe"
    shutil.copy2(exe_path, copied_exe)

    env = dict(os.environ)
    env["MSAP_SKIP_ELEVATION"] = "1"
    env["MSAP_OFFLINE_DIAGNOSTICS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("MSAP_ASSETS_DIR", None)

    # The app must not silently pick up templates from the checkout or embedded data.
    platform_cmd = [str(copied_exe), "--check-platform", "mscw"]
    missing = subprocess.run(platform_cmd, cwd=run_dir, env=env, timeout=120, check=False)
    log_path = run_dir / "logs/msap.log"
    assert missing.returncode == 1
    assert "Single-platform startup check failed" in log_path.read_text(encoding="utf8")

    # Reuse the identical executable with a separately exported sibling directory.
    subprocess.run(
        [sys.executable, "-m", "tools.build_assets", "--output", str(run_dir / "assets")],
        cwd=ROOT, env=env, timeout=120, check=True,
    )

    try:
        proc = subprocess.run(
            [str(copied_exe), "--test"],
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except OSError as exc:
        if getattr(exc, "winerror", None) == 740:
            pytest.fail(
                "MSAP.exe requires Administrator elevation (winerror 740) due to requireAdministrator manifest; "
                "run the smoke test from an elevated Windows shell/runner."
            )
        raise

    assert proc.returncode == 0, f"MSAP.exe --test failed ({proc.returncode})\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert (run_dir / "logs" / "msap.log").is_file(), "Expected rotating log file beside portable MSAP.exe"
    if proc.stdout:
        assert "Diagnostic Complete." in proc.stdout, f"Unexpected stdout:\n{proc.stdout}"
        assert "ONNX Model Missing" not in proc.stdout, f"Model missing in diagnostics:\n{proc.stdout}"
        assert "❌" not in proc.stdout, f"Diagnostic reported error:\n{proc.stdout}"

    result = subprocess.run(
        platform_cmd,
        cwd=run_dir, env=env, timeout=120, check=False,
    )
    assert result.returncode == 0
    assert "Single-platform assets loaded" in (run_dir/"logs"/"msap.log").read_text(encoding="utf8")

    # Leave the profile unspecified to verify that a fresh installation opens the
    # current desktop. This starts two real QProcess children but sends no keys.
    result = subprocess.run(
        [str(copied_exe), "--check-desktop"],
        cwd=run_dir, env=env, timeout=150, check=False,
    )
    log = (run_dir / "logs" / "msap.log").read_text(encoding="utf8")
    assert result.returncode == 0, log
    assert "Windows backends loaded: WindowsCapturer, WindowsDirectInput, RapidOCR" in log
    success = next(line for line in log.splitlines() if f"Desktop check passed: MSAP v{__version__}," in line)
    assert "magician" in success and "assassin" in success
    assert not (run_dir / "config" / "config_user.yaml").exists()
    # Verify redirected stdio also works in a windowed PyInstaller child.
    check = subprocess.run(
        [str(copied_exe), "--offline-performance"], cwd=run_dir, env=env,
        input=b'{"source":null,"samples":3}\n', capture_output=True, timeout=120, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    packets = [json.loads(line) for line in check.stdout.splitlines()]
    assert packets[0] == {"progress": [0, 9]} and packets[-2] == {"progress": [9, 9]}
    report = packets[-1]["report"]
    assert report["isolated"] and set(report["results"]) == {"balanced", "low", "performance"}
    assert all(group["n"] == 3 and set(group["stages"]) == {"match", "preview", "encode"}
               for group in report["results"].values())
