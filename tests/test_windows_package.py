"""Verification tests for Windows PyInstaller packaging and GitHub Actions workflow."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest
import yaml

from tools import _build_common, build_msap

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


def _expected_relative_files(rel_dir: str) -> set[str]:
    return {
        f"{dest}/{Path(src).name}".replace("\\", "/").lower()
        for src, dest in _build_common.collect_directory_datas(rel_dir)
    }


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


def test_msap_datas_include_mscw_classic_configs_and_templates():
    datas = build_msap._collect_msap_datas()
    collected_exact: set[str] = set()
    collected_globs: set[tuple[str, str]] = set()
    for src, dest in datas:
        norm_src = src.replace("\\", "/")
        norm_dest = dest.replace("\\", "/").strip("/")
        if "*" in norm_src:
            collected_globs.add((norm_src, norm_dest))
        else:
            collected_exact.add(f"{norm_dest}/{Path(norm_src).name}".lower())

    assert "config/config_default.yaml" in collected_exact
    assert "config/profiles/mscw_classic.yaml" in collected_exact
    assert "assets/models/mob_yolov8n.onnx" in collected_exact
    assert "rapidocr_onnxruntime/config.yaml" in collected_exact
    assert any(entry.startswith("rapidocr_onnxruntime/models/") and entry.endswith(".onnx") for entry in collected_exact)

    expected_profile_yamls = {
        f"config/profiles/mscw_classic/{p.name}".lower()
        for p in (ROOT / "config" / "profiles" / "mscw_classic").iterdir()
        if p.is_file() and p.suffix in (".yaml", ".yml")
    }
    assert expected_profile_yamls, "Expected YAML configs under config/profiles/mscw_classic"
    assert expected_profile_yamls <= collected_exact

    expected_templates = _expected_relative_files("assets/templates/profiles/mscw_classic")
    assert expected_templates, "Expected templates under assets/templates/profiles/mscw_classic"
    assert expected_templates <= collected_exact

    assert not any(
        Path(entry).name in {".ds_store", "thumbs.db", "ehthumbs.db", "desktop.ini"}
        or entry.endswith((".pyc", ".pyo", ".tmp"))
        for entry in collected_exact
    )
    assert any(src.endswith("resources/i18n/*.yaml") and dest == "resources/i18n" for src, dest in collected_globs)
    assert any(
        src.endswith("resources/command_books/*.py") and dest == "resources/command_books"
        for src, dest in collected_globs
    )


def test_msap_required_data_excludes_gitignored_maps():
    required = [item.lower() for item in build_msap.get_required_data_substrings()]
    assert not any("config/maps" in item for item in required)
    assert "config/profiles/mscw_classic.yaml" in required
    assert "assets/models/mob_yolov8n.onnx" in required
    assert "rapidocr_onnxruntime/config.yaml" in required
    assert "rapidocr_onnxruntime/models/" in required
    for p in (ROOT / "config" / "profiles" / "mscw_classic").iterdir():
        if p.is_file() and p.suffix in (".yaml", ".yml"):
            assert f"config/profiles/mscw_classic/{p.name}".lower() in required
    for entry in (ROOT / "assets" / "templates" / "profiles" / "mscw_classic").iterdir():
        if entry.is_dir() and entry.name != "__pycache__":
            assert f"assets/templates/profiles/mscw_classic/{entry.name}/".lower() in required


def test_msap_spec_hiddenimports_excludes_and_flags(tmp_path):
    spec_path = tmp_path / "MSAP.spec"
    build_msap.write_spec_file(str(spec_path))
    spec_text = spec_path.read_text(encoding="utf-8")

    analysis = _parse_spec_call(spec_text, "a")
    exe = _parse_spec_call(spec_text, "exe")

    hiddenimports = set(_literal_kw(analysis, "hiddenimports"))
    excludes = set(_literal_kw(analysis, "excludes"))

    assert "tools.trial_v127" in hiddenimports
    assert "benchmarks.mobs.v11.protocol" in hiddenimports
    assert "rapidocr_onnxruntime" in hiddenimports
    assert any(mod.startswith("onnxruntime.capi") for mod in hiddenimports)
    assert not any(mod.startswith("onnxruntime.transformers") for mod in hiddenimports)
    assert not any(mod.startswith("onnxruntime.quantization") for mod in hiddenimports)
    for win_mod in ("win32api", "win32con", "win32gui", "win32process", "win32ui", "pywintypes"):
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
    assert len(jobs) == 1
    job = next(iter(jobs.values()))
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
    assert upload["with"]["path"] == "release/MSAP.exe"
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

    from PyInstaller.archive.readers import CArchiveReader

    carch = CArchiveReader(str(exe_path))
    toc_norm = {k.replace("\\", "/").lower() for k in carch.toc.keys()}
    pyz = carch.open_embedded_archive("PYZ.pyz")
    pyz_lower = {k.lower() for k in pyz.toc.keys()}

    for mod in ("src.decision.single_platform", "tools.trial_v127", "benchmarks.mobs.v11.protocol"):
        assert mod in pyz_lower or any(k.startswith(mod + ".") for k in pyz_lower), f"Missing PYZ module: {mod}"

    expected_profile_yamls = _expected_relative_files("config/profiles/mscw_classic")
    missing_yamls = sorted(p for p in expected_profile_yamls if p.endswith((".yaml", ".yml")) and p not in toc_norm)
    assert not missing_yamls, f"Missing mscw_classic profile YAMLs in EXE: {missing_yamls}"

    expected_templates = _expected_relative_files("assets/templates/profiles/mscw_classic")
    missing_templates = sorted(expected_templates - toc_norm)
    assert not missing_templates, f"Missing mscw_classic templates in EXE: {missing_templates[:20]}"

    # Run --test from an isolated copy outside the repo to confirm portable standalone startup
    run_dir = tmp_path / "portable"
    run_dir.mkdir()
    copied_exe = run_dir / "MSAP.exe"
    shutil.copy2(exe_path, copied_exe)

    env = dict(os.environ)
    env["MSAP_SKIP_ELEVATION"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["QT_QPA_PLATFORM"] = "offscreen"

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
        [str(copied_exe), "--check-platform", "mscw_classic"],
        cwd=run_dir, env=env, timeout=120, check=False,
    )
    assert result.returncode == 0
    assert "Single-platform assets loaded" in (run_dir/"logs"/"msap.log").read_text(encoding="utf8")
