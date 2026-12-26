"""Regression tests for the Windows Qt and ONNX Runtime startup failure."""

import pytest

from tools import _msvc_runtime as runtime


def test_runtime_is_replaced_at_root_and_in_qt_only_by_exact_name():
    sources = {name: f"redist/{name}" for name in runtime.RUNTIME_DLLS}
    qt_dll = r"PyQt6\Qt6\bin\MSVCP140.dll"
    private = ("numpy.libs/msvcp140-private.dll", "numpy-private", "BINARY")
    other = ("images/example.png", "example.png", "DATA")
    bound = runtime.bind_runtime([
        ("MSVCP140.DLL", "old-root", "BINARY"),
        (qt_dll, "old-qt", "BINARY"),
        ("PyQt6/Qt6/bin/VCRUNTIME140_1.dll", "old-qt", "BINARY"),
        private,
        other,
    ], sources)
    assert (qt_dll, sources["msvcp140.dll"], "BINARY") in bound
    assert ("PyQt6/Qt6/bin/VCRUNTIME140_1.dll", sources["vcruntime140_1.dll"], "BINARY") in bound
    assert private in bound and other in bound
    roots = [entry for entry in bound if entry[0].lower() in sources]
    assert roots == [(name, path, "BINARY") for name, path in sources.items()]


def test_verify_rejects_stale_qt_mixed_versions_and_missing_root(monkeypatch):
    # Use version tuples in place of PE data to exercise this policy on non-Windows CI.
    monkeypatch.setattr(runtime, "_runtime_version", lambda _name, data: tuple(data))
    current = bytes([14, 51, 1, 0])
    qt_dll = r"PyQt6\Qt6\bin\MSVCP140.dll"
    files = [(name.upper(), current) for name in runtime.ROOT_DLLS]
    assert runtime._verify_files(files + [(qt_dll, current)]) == "14.51.1.0"
    with pytest.raises(RuntimeError, match=r"MSVCP140.dll.*14\.26"):
        runtime._verify_files(files + [(qt_dll, bytes([14, 26, 1, 0]))])
    with pytest.raises(RuntimeError, match="Mixed"):
        runtime._verify_files(files + [(qt_dll, bytes([14, 44, 1, 0]))])
    with pytest.raises(RuntimeError, match="Missing.*msvcp140.dll"):
        runtime._verify_files(files[1:] + [(qt_dll, current)])


def test_explicit_redist_does_not_fall_back_to_another_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("MSAP_VC_REDIST_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="MSAP_VC_REDIST_DIR"):
        runtime.runtime_sources()


def test_reject_invalid_runtime_file():
    pytest.importorskip("pefile")
    with pytest.raises(RuntimeError, match="Invalid VC"):
        runtime._runtime_version("msvcp140.dll", b"bad DLL")


def test_archive_check_rejects_old_qt_copy_even_with_new_root(monkeypatch, tmp_path):
    writers = pytest.importorskip("PyInstaller.archive.writers")
    monkeypatch.setattr(runtime, "_runtime_version", lambda _name, data: tuple(data))
    current, stale = tmp_path / "current", tmp_path / "stale"
    current.write_bytes(bytes([14, 51, 1, 0]))
    stale.write_bytes(bytes([14, 26, 1, 0]))
    entries = [(name, str(current), True, "b") for name in runtime.ROOT_DLLS]
    entries.append(("PyQt6/Qt6/bin/MSVCP140.dll", str(stale), True, "b"))
    archive = str(tmp_path / "test.pkg")
    writers.CArchiveWriter(archive, entries, "python3.dll")
    with pytest.raises(RuntimeError, match=r"PyQt6.*14\.26"):
        runtime.verify_runtime(archive)
