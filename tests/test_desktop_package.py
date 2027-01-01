"""Offline tests for tools/_desktop_package.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools._desktop_package import (
    DEFAULT_CONFIG,
    MSCW_CLASSIC_CONFIGS,
    LAYOUT_CONFIGS,
    PROFILE_CONFIGS,
    REQUIRED_STATIC_FILES,
    config_files,
    verify_desktop_data,
)

ROOT = Path(__file__).resolve().parents[1]

BASE_OCR_MODELS = (
    "rapidocr_onnxruntime/models/ch_PP-OCRv4_det_infer.onnx",
    "rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx",
    "rapidocr_onnxruntime/models/ch_ppocr_mobile_v2.0_cls_infer.onnx",
)

THIRD_PARTY_FILES = (
    "PyQt6/Qt6/resources/icudtl.dat",
    "PyQt6/Qt6/resources/MSAP.ico",
    "some_pkg/resources/i18n/en_US.yaml",
    "some_pkg/config/default.yaml",
    "some_pkg/assets/icon.png",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "vcruntime140.dll",
    "onnxruntime/capi/onnxruntime.dll",
)


def _touch(root: Path, rel: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("ok: true\n", encoding="utf-8")
    return path


def _make_minimal_root(tmp_path: Path, *, with_layout: bool = False) -> Path:
    root = tmp_path / "export"
    for rel in (*PROFILE_CONFIGS, *MSCW_CLASSIC_CONFIGS):
        _touch(root, rel)
    if with_layout:
        for rel in LAYOUT_CONFIGS:
            _touch(root, rel)
    else:
        _touch(root, "config/profiles/mscw_modern.yaml")
    return root


def _valid_bundle(root: Path) -> list[str]:
    return [*config_files(root), *REQUIRED_STATIC_FILES, *BASE_OCR_MODELS, *THIRD_PARTY_FILES]


def test_current_tree_manifest_covers_all_official_configs():
    found = config_files(ROOT)
    assert found == tuple(sorted(found))
    assert len(found) == len(set(found))
    assert all("\\" not in p for p in found)
    assert DEFAULT_CONFIG not in found
    assert "config/profiles/classic_cn.yaml" in found
    assert "config/profiles/mscw.yaml" in found
    assert "config/profiles/mscw_classic.yaml" not in found
    assert "config/profiles/mscw_modern.yaml" not in found
    expected_layout = set(LAYOUT_CONFIGS) if (ROOT / "config/layouts").is_dir() else set()

    assert set(found) == {*PROFILE_CONFIGS, *MSCW_CLASSIC_CONFIGS, *expected_layout}
    verify_desktop_data(_valid_bundle(ROOT), ROOT)


def test_export_tree_ignores_private_temp_and_legacy_configs(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    for extra in (
        "config/config_user.yaml",
        "resources/routines/private.csv",
        "config/maps/henesy.yaml",
        "config/profiles/classic_cn/extra.yaml",
        "config/profiles/mscw_classic.yaml",
        "config/profiles/mscw_modern.yaml",
        "config/profiles/mscw_classic/characters/private.yaml",
        "config/profiles/mscw_classic/v10.yaml.tmp",
        "config/profiles/mscw_classic/.DS_Store",
    ):
        _touch(root, extra)

    found = config_files(root)
    assert DEFAULT_CONFIG not in found
    assert set(found) == {*PROFILE_CONFIGS, *MSCW_CLASSIC_CONFIGS}
    assert not (root / "assets").exists()
    assert not (root / ".git").exists()
    verify_desktop_data(_valid_bundle(root), root)


def test_migrated_export_requires_modern_layout(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    (root / "config/profiles/mscw_modern.yaml").unlink()
    with pytest.raises(RuntimeError, match="config/layouts"):
        config_files(root)
    (root / "config/layouts").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="config/layouts/mscw/modern.yaml"):
        config_files(root)

    _touch(root, "config/layouts/mscw/modern.yaml")
    _touch(root, "config/layouts/mscw/private.yaml")
    with pytest.raises(RuntimeError, match="config/layouts/classic_cn/modern.yaml"):
        config_files(root)
    _touch(root, "config/layouts/classic_cn/modern.yaml")
    found = config_files(root)
    assert "config/layouts/classic_cn/modern.yaml" in found
    assert "config/layouts/mscw/modern.yaml" in found
    assert "config/layouts/mscw/private.yaml" not in found
    verify_desktop_data(_valid_bundle(root), root)

    with pytest.raises(RuntimeError, match="config/layouts/mscw/private.yaml"):
        verify_desktop_data([*_valid_bundle(root), "config/layouts/mscw/private.yaml"], root)

    without_modern = [p for p in _valid_bundle(root) if p != "config/layouts/mscw/modern.yaml"]
    with pytest.raises(RuntimeError, match="config/layouts/mscw/modern.yaml"):
        verify_desktop_data(without_modern, root)


def test_layouts_file_and_missing_official_config_fail(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    _touch(root, "config/layouts")
    with pytest.raises(RuntimeError, match="config/layouts"):
        config_files(root)

    (root / "config/layouts").unlink()
    (root / "config/profiles/mscw_classic/v132.yaml").unlink()
    with pytest.raises(RuntimeError, match="config/profiles/mscw_classic/v132.yaml"):
        config_files(root)


def test_symlinks_rejected_for_files_and_dirs(tmp_path: Path):
    outside = _touch(tmp_path, "outside.yaml")

    file_root = _make_minimal_root(tmp_path / "file_sym")
    target = file_root / "config/profiles/mscw_classic/v10.yaml"
    target.unlink()
    try:
        target.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("The Windows account cannot create symlinks. Junction coverage runs separately.")
        raise
    with pytest.raises(RuntimeError, match="Symlink"):
        config_files(file_root)

    internal_root = _make_minimal_root(tmp_path / "internal_sym")
    secret = _touch(internal_root, "config/config_user.yaml")
    char = internal_root / "config/profiles/mscw_classic/characters/shiftgolf.yaml"
    char.unlink()
    char.symlink_to(secret)
    with pytest.raises(RuntimeError, match="Symlink"):
        config_files(internal_root)

    broken_root = _make_minimal_root(tmp_path / "broken_sym")
    (broken_root / "config/layouts").symlink_to(tmp_path / "does_not_exist")
    with pytest.raises(RuntimeError, match="Symlink"):
        config_files(broken_root)

    dir_root = _make_minimal_root(tmp_path / "dir_sym")
    ext_layouts = tmp_path / "ext_layouts"
    _touch(ext_layouts, "mscw/modern.yaml")
    (dir_root / "config/layouts").symlink_to(ext_layouts)
    with pytest.raises(RuntimeError, match="Symlink"):
        config_files(dir_root)


@pytest.mark.parametrize("relative", [
    "config/profiles/mscw_classic/v10.yaml",
    "config/profiles/mscw_classic/characters",
    "config/layouts",
])
def test_any_link_in_the_manifest_path_blocks_packaging(tmp_path, monkeypatch, relative):
    root = _make_minimal_root(tmp_path, with_layout=True)
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p == root / relative or original(p))
    with pytest.raises(RuntimeError, match="Symlink"):
        config_files(root)


@pytest.mark.windows
def test_windows_junction_to_private_layout_inside_export_is_rejected(tmp_path):
    import _winapi

    if not hasattr(Path, "is_junction") or not hasattr(_winapi, "CreateJunction"):
        pytest.skip("Windows junction test requires CPython 3.12 or newer")
    root = _make_minimal_root(tmp_path)
    private = root / "config/private_layout"
    _touch(private, "mscw/modern.yaml")
    link = root / "config/layouts"
    _winapi.CreateJunction(str(private), str(link))
    try:
        assert link.is_junction() and link.resolve() == private.resolve()
        with pytest.raises(RuntimeError, match="junction"):
            config_files(root)
    finally:
        link.rmdir()
    assert (private / "mscw/modern.yaml").is_file()


def test_verify_accepts_mixed_separators_case_and_generators(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    items = _valid_bundle(root)
    mixed = [
        item.replace("/", "\\").upper() if idx % 2 == 0 else f"./{item}"
        for idx, item in enumerate(items)
    ]
    verify_desktop_data((p for p in mixed), root)


@pytest.mark.parametrize(
    "drop_path",
    [
        "config/profiles/mscw.yaml",
        "config/profiles/mscw_classic/jobs/assassin.yaml",
        "config/config_default.yaml",
        "resources/ui/pixel-map.png",
        "resources/ui/logo.png",
        "resources/icons/MSAP.ico",
        "resources/i18n/en_US.yaml",
        "resources/i18n/zh_CN.yaml",
        "resources/i18n/zh_TW.yaml",
        "rapidocr_onnxruntime/config.yaml",
        *BASE_OCR_MODELS,
    ],
)
def test_verify_rejects_missing_required_file(tmp_path: Path, drop_path: str):
    root = _make_minimal_root(tmp_path)
    bundle = [p for p in _valid_bundle(root) if p != drop_path]
    with pytest.raises(RuntimeError, match="Missing desktop package files"):
        verify_desktop_data(bundle, root)


def test_verify_requires_exact_ocr_model_tokens_not_substrings(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    bundle = [
        p
        for p in _valid_bundle(root)
        if p not in BASE_OCR_MODELS
    ] + [
        "rapidocr_onnxruntime/models/detect.onnx",
        "rapidocr_onnxruntime/models/direct.onnx",
        "rapidocr_onnxruntime/models/subclass.onnx",
    ]
    with pytest.raises(RuntimeError) as exc_info:
        verify_desktop_data(bundle, root)
    msg = str(exc_info.value)
    assert "det" in msg and "rec" in msg and "cls" in msg


@pytest.mark.parametrize(
    "bad_path",
    [
        "assets/templates/profiles/mscw_classic/player_template.png",
        "build/assassin/record/1.jpg",
        "config/profiles/mscw_classic/monster_evidence.json",
        "ASSETS\\Models\\mob_yolov8n.onnx",
        "models/mob_yolov8n.onnx",
        "rapidocr_onnxruntime/models/mob_yolov8n.onnx",
        "yolov8s.pt",
        "config/config_user.yaml",
        "resources/routines/private.csv",
        "config/maps/henesy.yaml",
        "config/profiles/mscw_classic.yaml",
        "config/profiles/mscw_modern.yaml",
        "config/profiles/classic_cn/extra.yaml",
        "config/profiles/mscw_classic/characters/private.yaml",
        "config/layouts/mscw/modern.yaml",
        "foo/../config/config_user.yaml",
        "resources/../assets/foo.png",
        "../assets/foo.png",
    ],
)
def test_verify_rejects_forbidden_files(tmp_path: Path, bad_path: str):
    root = _make_minimal_root(tmp_path)
    with pytest.raises(RuntimeError, match="Forbidden desktop package files"):
        verify_desktop_data([*_valid_bundle(root), bad_path], root)


def test_third_party_resources_do_not_satisfy_or_break_verification(tmp_path: Path):
    root = _make_minimal_root(tmp_path)
    # Without top-level resources/icons/MSAP.ico and resources/i18n/en_US.yaml,
    # similarly named third-party files must not mask the missing required entries.
    bundle = [
        p
        for p in _valid_bundle(root)
        if p not in {"resources/icons/MSAP.ico", "resources/i18n/en_US.yaml"}
    ]
    with pytest.raises(RuntimeError) as exc_info:
        verify_desktop_data(bundle, root)
    msg = str(exc_info.value)
    assert "resources/icons/msap.ico" in msg
    assert "resources/i18n/en_us.yaml" in msg
