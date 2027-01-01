"""Offline unit tests for src.core.template_library using synthetic assets only."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import template_library as tl
from src.core.template_library import TemplateLibrary


def _make_png_bytes(bgra_or_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", bgra_or_bgr)
    assert ok
    return encoded.tobytes()


def _make_monster_png(
    fg_bgr: tuple[int, int, int] = (20, 80, 200),
    transparent_bgr: tuple[int, int, int] = (0, 0, 0),
    *,
    size: tuple[int, int] = (4, 4),
) -> bytes:
    h, w = size
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[:, :, :3] = transparent_bgr
    img[:, :, 3] = 0
    img[1:-1, 1:-1, :3] = fg_bgr
    img[1:-1, 1:-1, 3] = 255
    return _make_png_bytes(img)


def _make_item_png(bgr: tuple[int, int, int] = (220, 180, 40), *, rgba: bool = False) -> bytes:
    if rgba:
        img = np.zeros((4, 4, 4), dtype=np.uint8)
        img[1:3, 1:3] = (*bgr, 255)
        return _make_png_bytes(img)
    img = np.full((4, 4, 3), bgr, dtype=np.uint8)
    return _make_png_bytes(img)


def _write_release_library(
    root: Path,
    entries: list[dict],
    objects: dict[str, bytes],
    *,
    background_bgr: list[int] | None = None,
) -> None:
    obj_dir = root / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)
    for sha, data in objects.items():
        (obj_dir / f"{sha}.png").write_bytes(data)
    doc: dict = {"version": 1, "entries": entries}
    if background_bgr is not None:
        doc["background_bgr"] = background_bgr
    (root / "index.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_oversized_header_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IEND", b"")


def test_pet_hunger_is_local_verified_and_explicitly_selected(tmp_path):
    root, user = tmp_path / "release", tmp_path / "local"
    lib = TemplateLibrary(root, user_root=user)
    data = np.arange(64, dtype=np.uint8).reshape((8, 8))
    first, second = map(_make_png_bytes, (data, data[:, ::-1]))
    lib.add_pose("mscw", "item", "pig", "Coin", first)
    lib.set_status("mscw", "item", "pig", "verified", evidence="drop")
    row = lib.add_pose("mscw", "pet_hungry", "pig", "Pig", first)
    one = row["poses"][0]["sha256"]
    assert lib.active_pet_hunger("mscw") is None
    assert not [e for e in lib.entries("classic_cn") if e["kind"] == "pet_hungry"]
    with pytest.raises(ValueError):
        lib.set_active_pet_hunger("mscw", "pig", one)
    with pytest.raises(ValueError):
        lib.set_status("classic_cn", "pet_hungry", "pig", "verified", evidence="other")
    with pytest.raises(ValueError):
        lib.set_status("mscw", "pet_hungry", "pig", "verified")
    lib.set_status("mscw", "pet_hungry", "pig", "verified", evidence="local replay")
    assert lib.active_pet_hunger("mscw") is None
    with pytest.raises(ValueError):
        lib.set_active_pet_hunger("mscw", "pig", "0" * 64)
    lib.set_active_pet_hunger("mscw", "pig", one)
    assert TemplateLibrary(root, user_root=user).active_pet_hunger("mscw") == first
    assert lib.active_pet_hunger("classic_cn") is None
    # A duplicate save is a no-op. A distinct pose revokes the selection.
    lib.add_pose("mscw", "pet_hungry", "pig", "Pig", first)
    assert lib.active_pet_hunger("mscw") == first
    row = lib.add_pose("mscw", "pet_hungry", "pig", "Pig", second)
    assert row["status"] == "candidate" and lib.active_pet_hunger("mscw") is None
    lib.set_status("mscw", "pet_hungry", "pig", "verified", evidence="both poses")
    lib.set_active_pet_hunger("mscw", "pig", row["poses"][1]["sha256"])
    assert lib.active_pet_hunger("mscw") == second
    lib.add_pose("mscw", "pet_hungry", "cat", "Cat", first)
    lib.set_status("mscw", "pet_hungry", "cat", "verified", evidence="cat")
    lib.set_active_pet_hunger("mscw", "cat", one)
    assert lib.active_pet_hunger("mscw") == first
    lib.set_status("mscw", "pet_hungry", "cat", "disabled")
    assert lib.active_pet_hunger("mscw") is None


def test_pet_hunger_rejects_mask_uniform_and_changed_assets(tmp_path):
    user = tmp_path / "local"
    lib = TemplateLibrary(tmp_path / "release", user_root=user)
    for png in (_make_monster_png(), _make_item_png(), _make_png_bytes(np.arange(4, dtype=np.uint8).reshape(2, 2))):
        with pytest.raises(ValueError):
            lib.add_pose("mscw", "pet_hungry", "cat", "Cat", png)
    image = _make_png_bytes(np.arange(64, dtype=np.uint8).reshape((8, 8)))
    digest = lib.add_pose("mscw", "pet_hungry", "cat", "Cat", image)["poses"][0]["sha256"]
    lib.set_status("mscw", "pet_hungry", "cat", "verified", evidence="checked")
    lib.set_active_pet_hunger("mscw", "cat", digest)
    index = user / "index.json"
    saved = index.read_bytes()
    for field, value in (("active_sha256", "f" * 64), ("verified_sha256", "a" * 64), ("status", "candidate")):
        doc = json.loads(saved)
        doc["entries"][0]["profiles"]["mscw"][field] = value
        index.write_text(json.dumps(doc), encoding="utf8")
        with pytest.raises(ValueError):
            lib.active_pet_hunger("mscw")
    index.write_bytes(saved)
    (user / "objects" / f"{digest}.png").write_bytes(_make_item_png())
    with pytest.raises(ValueError, match="digest"):
        lib.active_pet_hunger("mscw")
    damaged = lib.entries("mscw")[0]
    assert damaged["error"] and not damaged["poses"] and damaged["active_sha256"] == digest
    lib.set_active_pet_hunger("mscw", "cat", None)
    assert lib.active_pet_hunger("mscw") is None


def test_pet_archive_transfers_evidence_without_enabling_input(tmp_path):
    from src.core.profile_archive import ProfileArchive
    path = "config/local_templates"
    old, new = tmp_path / "old", tmp_path / "new"
    source = TemplateLibrary(tmp_path / "release", user_root=old / path)
    target = TemplateLibrary(tmp_path / "release", user_root=new / path)
    image = _make_png_bytes(np.arange(64, dtype=np.uint8).reshape((8, 8)))
    digest = source.add_pose("mscw", "pet_hungry", "cat", "Cat", image)["poses"][0]["sha256"]
    source.set_status("mscw", "pet_hungry", "cat", "verified", evidence="checked")
    source.set_active_pet_hunger("mscw", "cat", digest)
    importer = ProfileArchive(new)
    assert importer.apply(old)["written"] == 2
    assert target.entries("mscw")[0]["evidence"] == "checked"
    assert target.active_pet_hunger("mscw") is None
    target.set_active_pet_hunger("mscw", "cat", digest)
    assert importer.apply(old, overwrite=True)["written"] == 0
    assert target.active_pet_hunger("mscw") == image


def test_init_does_not_touch_filesystem_or_import_missing_assets_root(tmp_path):
    root = tmp_path / "missing_release"
    user_root = tmp_path / "missing_user"
    lib_default = TemplateLibrary()
    assert lib_default is not None

    lib = TemplateLibrary(root=root, user_root=user_root)
    assert not root.exists()
    assert not user_root.exists()
    assert lib.entries("mscw") == []
    assert not root.exists()
    assert not user_root.exists()


def test_empty_library_add_pose_and_set_status(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)

    item_png = _make_item_png((10, 20, 30))
    row = lib.add_pose("mscw", "item", "red_potion", "potion_0.png", item_png, source="synthetic")
    assert row["kind"] == "item"
    assert row["id"] == "red_potion"
    assert row["name"] == "red_potion"
    assert row["status"] == "candidate"
    assert row["evidence"] == ""
    assert len(row["poses"]) == 1
    assert row["poses"][0]["name"] == "potion_0.png"
    assert row["poses"][0]["source"] == "synthetic"
    expected_sha = hashlib.sha256(item_png).hexdigest()
    assert row["poses"][0]["sha256"] == expected_sha
    assert Path(row["poses"][0]["path"]).read_bytes() == item_png
    assert not root.exists()

    if os.name == "posix":
        mode = Path(row["poses"][0]["path"]).stat().st_mode
        assert (mode & 0o111) == 0
        idx_mode = (user_root / "index.json").stat().st_mode
        assert (idx_mode & 0o111) == 0

    # Other profiles see the entry as disabled with a preview, without inheriting permission.
    other = lib.entries("classic_cn")
    assert len(other) == 1
    assert other[0]["status"] == "disabled"
    assert other[0]["poses"][0]["path"] == row["poses"][0]["path"]

    # Verified requires evidence.
    with pytest.raises(ValueError, match="evidence"):
        lib.set_status("mscw", "item", "red_potion", "verified")
    with pytest.raises(ValueError, match="evidence"):
        lib.set_status("mscw", "item", "red_potion", "verified", evidence="   ")

    lib.set_status("mscw", "item", "red_potion", "verified", evidence="offline fixture check")
    updated = lib.entries("mscw")[0]
    assert updated["status"] == "verified"
    assert updated["evidence"] == "offline fixture check"
    assert len(updated["poses"]) == 1


def test_monster_transparent_pixels_filled_from_index_background_bgr(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    bg_bgr = [11, 22, 33]
    _write_release_library(root, [], {}, background_bgr=bg_bgr)
    lib = TemplateLibrary(root=root, user_root=user_root)

    raw_png = _make_monster_png(fg_bgr=(100, 150, 200), transparent_bgr=(0, 0, 0))
    row = lib.add_pose("mscw", "monster", "test_slime", "slime.png", raw_png)
    stored_path = Path(row["poses"][0]["path"])
    stored_bytes = stored_path.read_bytes()
    assert row["poses"][0]["sha256"] == hashlib.sha256(stored_bytes).hexdigest()

    decoded = cv2.imdecode(np.frombuffer(stored_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None and decoded.shape == (4, 4, 4)
    transparent = decoded[:, :, 3] == 0
    opaque = decoded[:, :, 3] == 255
    assert np.all(decoded[transparent, :3] == np.asarray(bg_bgr, dtype=np.uint8))
    assert np.all(decoded[opaque, :3] == np.asarray([100, 150, 200], dtype=np.uint8))

    # Re-adding the same foreground with a different transparent RGB normalizes & deduplicates.
    raw_alt = _make_monster_png(fg_bgr=(100, 150, 200), transparent_bgr=(255, 0, 255))
    row2 = lib.add_pose("mscw", "monster", "test_slime", "slime_dup.png", raw_alt)
    assert len(row2["poses"]) == 1
    assert row2["poses"][0]["sha256"] == row["poses"][0]["sha256"]
    assert len(list((user_root / "objects").glob("*.png"))) == 1


def test_monster_background_bgr_from_profile_yaml_and_missing_rejected(tmp_path, monkeypatch):
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "custom_prof.yaml").write_text(
        "vision:\n  detection:\n    template_benchmark:\n      background_bgr: [5, 10, 15]\n",
        encoding="utf-8",
    )
    (profiles_dir / "no_bg.yaml").write_text("vision:\n  detection: {}\n", encoding="utf-8")

    monkeypatch.setattr("src.core.paths.resolve_resource_dirs", lambda rel: [str(profiles_dir)])

    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)

    raw_png = _make_monster_png(fg_bgr=(40, 80, 120), transparent_bgr=(200, 200, 200))
    row = lib.add_pose("custom_prof", "monster", "blob", "blob.png", raw_png)
    decoded = cv2.imread(row["poses"][0]["path"], cv2.IMREAD_UNCHANGED)
    assert np.all(decoded[decoded[:, :, 3] == 0, :3] == np.asarray([5, 10, 15], dtype=np.uint8))

    # No background_bgr in index.json or profile YAML -> must fail (no hardcoded fallback).
    with pytest.raises(ValueError, match="background_bgr"):
        lib.add_pose("no_bg", "monster", "blob", "blob2.png", raw_png)


def test_monster_rejects_non_rgba_and_empty_alpha(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    _write_release_library(root, [], {}, background_bgr=[1, 2, 3])
    lib = TemplateLibrary(root=root, user_root=user_root)

    rgb_png = _make_item_png((10, 20, 30), rgba=False)
    with pytest.raises(ValueError, match="RGBA"):
        lib.add_pose("mscw", "monster", "slime", "slime.png", rgb_png)

    empty_rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="foreground"):
        lib.add_pose("mscw", "monster", "slime", "slime.png", _make_png_bytes(empty_rgba))


def test_dedup_across_profiles_and_filename_collision(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    _write_release_library(root, [], {}, background_bgr=[7, 8, 9])
    lib = TemplateLibrary(root=root, user_root=user_root)

    png_a = _make_item_png((10, 10, 10))
    png_b = _make_item_png((90, 90, 90))
    sha_a = hashlib.sha256(png_a).hexdigest()
    sha_b = hashlib.sha256(png_b).hexdigest()

    r1 = lib.add_pose("mscw", "item", "coin", "coin.png", png_a)
    r2 = lib.add_pose("classic_cn", "item", "coin", "coin.png", png_a)
    assert r1["poses"][0]["sha256"] == r2["poses"][0]["sha256"] == sha_a
    # Same content across two profiles stored only once.
    assert len(list((user_root / "objects").glob("*.png"))) == 1

    # Different content with same filename must NOT overwrite existing pose or file.
    r3 = lib.add_pose("mscw", "item", "coin", "coin.png", png_b)
    assert len(r3["poses"]) == 2
    assert r3["poses"][0]["name"] == "coin.png"
    assert r3["poses"][0]["sha256"] == sha_a
    assert r3["poses"][1]["name"] == "coin_2.png"
    assert r3["poses"][1]["sha256"] == sha_b
    assert len(list((user_root / "objects").glob("*.png"))) == 2

    # Duplicate content on the same profile is ignored cleanly.
    r4 = lib.add_pose("mscw", "item", "coin", "coin_again.png", png_a)
    assert len(r4["poses"]) == 2


def test_diff_persistence_upgrade_preserves_user_and_new_release_poses(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"

    pose_a = _make_monster_png(fg_bgr=(10, 20, 30), transparent_bgr=(0, 255, 0))
    pose_b = _make_monster_png(fg_bgr=(30, 40, 50), transparent_bgr=(0, 255, 0))
    pose_c = _make_monster_png(fg_bgr=(50, 60, 70), transparent_bgr=(0, 255, 0))
    pose_user = _make_monster_png(fg_bgr=(70, 80, 90), transparent_bgr=(0, 255, 0))
    sha_a = hashlib.sha256(pose_a).hexdigest()
    sha_b = hashlib.sha256(pose_b).hexdigest()
    sha_c = hashlib.sha256(pose_c).hexdigest()
    sha_u = hashlib.sha256(pose_user).hexdigest()

    v1_entries = [
        {
            "kind": "monster",
            "id": "green_slime",
            "name": "绿水灵",
            "profiles": {
                "mscw": {
                    "status": "candidate",
                    "evidence": "",
                    "poses": [{"sha256": sha_a, "name": "slime_a.png"}],
                },
                "classic_cn": {
                    "status": "verified",
                    "evidence": "cn release",
                    "poses": [{"sha256": sha_b, "name": "slime_b.png"}],
                },
            },
        },
        {
            "kind": "monster",
            "id": "stump",
            "name": "木妖",
            "profiles": {
                "mscw": {
                    "status": "verified",
                    "evidence": "v1 verified",
                    "poses": [{"sha256": sha_b, "name": "stump_b.png"}],
                },
            },
        },
    ]
    _write_release_library(
        root,
        v1_entries,
        {sha_a: pose_a, sha_b: pose_b},
        background_bgr=[0, 255, 0],
    )
    lib = TemplateLibrary(root=root, user_root=user_root)

    # 1. Verify status override persists ONLY the diff (no release poses or other entries).
    lib.set_status("mscw", "monster", "green_slime", "verified", evidence="frame 100")
    user_doc = json.loads((user_root / "index.json").read_text(encoding="utf-8"))
    assert len(user_doc["entries"]) == 1
    assert user_doc["entries"][0]["id"] == "green_slime"
    assert list(user_doc["entries"][0]["profiles"].keys()) == ["mscw"]
    assert user_doc["entries"][0]["profiles"]["mscw"]["poses"] == []

    # 2. Local unconfirmed pose added to a release-verified entry MUST NOT stay verified.
    stump_row = lib.add_pose("mscw", "monster", "stump", "stump_new.png", pose_user)
    assert stump_row["status"] == "candidate"
    assert stump_row["evidence"] == ""
    assert [p["sha256"] for p in stump_row["poses"]] == [sha_b, sha_u]

    # Adding a pose with status='verified' directly must be rejected (no evidence param).
    with pytest.raises(ValueError, match="evidence"):
        lib.add_pose("mscw", "monster", "stump", "stump_v.png", pose_c, status="verified")

    # 3. Upgrade release library to v2: adds pose_c to green_slime and renames display name.
    v2_entries = [
        {
            "kind": "monster",
            "id": "green_slime",
            "name": "绿水灵V2",
            "profiles": {
                "mscw": {
                    "status": "candidate",
                    "evidence": "",
                    "poses": [
                        {"sha256": sha_a, "name": "slime_a.png"},
                        {"sha256": sha_c, "name": "slime_c.png"},
                    ],
                },
                "classic_cn": {
                    "status": "verified",
                    "evidence": "cn release",
                    "poses": [{"sha256": sha_b, "name": "slime_b.png"}],
                },
            },
        },
        {
            "kind": "monster",
            "id": "stump",
            "name": "木妖",
            "profiles": {
                "mscw": {
                    "status": "verified",
                    "evidence": "v2 verified",
                    "poses": [
                        {"sha256": sha_b, "name": "stump_b.png"},
                        {"sha256": sha_c, "name": "stump_c.png"},
                    ],
                },
            },
        },
    ]
    _write_release_library(
        root,
        v2_entries,
        {sha_a: pose_a, sha_b: pose_b, sha_c: pose_c},
        background_bgr=[0, 255, 0],
    )

    merged = {r["id"]: r for r in lib.entries("mscw")}
    assert merged["green_slime"]["name"] == "绿水灵V2"
    assert merged["green_slime"]["status"] == "candidate"
    assert merged["green_slime"]["evidence"] == ""
    assert [p["sha256"] for p in merged["green_slime"]["poses"]] == [sha_a, sha_c]

    assert merged["stump"]["status"] == "candidate"
    assert merged["stump"]["evidence"] == ""
    assert [p["sha256"] for p in merged["stump"]["poses"]] == [sha_b, sha_c, sha_u]

    # Resetting green_slime back to release status prunes its diff from user_root/index.json.
    lib.set_status("mscw", "monster", "green_slime", "candidate")
    user_doc_after = json.loads((user_root / "index.json").read_text(encoding="utf-8"))
    assert [e["id"] for e in user_doc_after["entries"]] == ["stump"]

    # Adding an existing verified release pose does NOT downgrade verified status.
    lib.set_status("mscw", "monster", "green_slime", "verified", evidence="re-verified")
    dup_rel = lib.add_pose("mscw", "monster", "green_slime", "slime_a.png", pose_a)
    assert dup_rel["status"] == "verified"
    assert dup_rel["evidence"] == "re-verified"


def _replace_coin_release(root: Path, png: bytes, *, name: str = "coin.png") -> str:
    sha = hashlib.sha256(png).hexdigest()
    entries = [{
        "kind": "item", "id": "coin", "name": "Coin",
        "profiles": {"mscw": {"status": "candidate", "poses": [{"sha256": sha, "name": name}]}},
    }]
    _write_release_library(root, entries, {sha: png})
    for obj in (root / "objects").glob("*.png"):
        if obj.stem != sha:
            obj.unlink()
    return sha


@pytest.mark.parametrize("status", ["disabled", "excluded", "candidate", "verified"])
def test_shared_pose_retired_does_not_break_other_entries_or_auto_activate(tmp_path, status):
    root, user = tmp_path / "release", tmp_path / "user"
    old = _replace_coin_release(root, _make_item_png())
    lib = TemplateLibrary(root=root, user_root=user)
    lib.add_pose("classic_cn", "item", "other", "other.png", _make_item_png((1, 2, 3)))
    lib.set_status("classic_cn", "item", "coin", "candidate")
    assert lib.entries("classic_cn")[0]["status"] == "candidate"
    lib.set_status("classic_cn", "item", "coin", status, evidence="A" if status == "verified" else "")
    if status in ("disabled", "excluded"):
        assert old not in (user / "index.json").read_text(encoding="utf-8")

    new = _replace_coin_release(root, _make_item_png((4, 5, 6)))
    rows = {row["id"]: row for row in lib.entries("classic_cn")}
    assert rows["other"]["status"] == "candidate"
    assert rows["coin"]["status"] == ("excluded" if status == "excluded" else "disabled")
    assert rows["coin"]["evidence"] == ""
    assert [p["sha256"] for p in rows["coin"]["poses"]] == [new]
    lib.set_status("classic_cn", "item", "coin", "verified", evidence="B")
    assert lib.entries("classic_cn")[0]["status"] == "verified"
    assert lib.entries("mscw")[0]["status"] == "candidate"


def test_reimport_retired_shared_pose_creates_local_image(tmp_path):
    root, user = tmp_path / "release", tmp_path / "user"
    original = _make_item_png()
    old = _replace_coin_release(root, original)
    lib = TemplateLibrary(root=root, user_root=user)
    lib.set_status("classic_cn", "item", "coin", "candidate")
    _replace_coin_release(root, _make_item_png((2, 3, 4)))
    row = lib.add_pose("classic_cn", "item", "coin", "keep.png", original)
    assert row["status"] == "candidate"
    assert [p["sha256"] for p in row["poses"]] == [old]
    assert (user / "objects" / f"{old}.png").read_bytes() == original


def test_legacy_disabled_overlay_skips_retired_reference_but_keeps_import(tmp_path):
    root, user = tmp_path / "release", tmp_path / "user"
    retired = _make_item_png()
    imported = _make_item_png((9, 8, 7))
    sha = hashlib.sha256(imported).hexdigest()
    poses = [{"sha256": hashlib.sha256(retired).hexdigest(), "name": "retired.png"},
             {"sha256": sha, "name": "keep.png"}]
    _write_release_library(user, [{
        "kind": "item", "id": "coin", "name": "Coin",
        "profiles": {"classic_cn": {"status": "disabled", "poses": poses}},
    }], {sha: imported})
    _replace_coin_release(root, _make_item_png((3, 2, 1)))
    before = (user / "index.json").read_bytes()
    lib = TemplateLibrary(root=root, user_root=user)
    assert [p["sha256"] for p in lib.entries("classic_cn")[0]["poses"]] == [sha]
    assert (user / "index.json").read_bytes() == before
    lib.set_status("classic_cn", "item", "coin", "candidate")
    assert Path(lib.entries("classic_cn")[0]["poses"][0]["path"]).read_bytes() == imported


def test_disable_borrowed_pose_preserves_local_import_and_integrity_check(tmp_path):
    root, user = tmp_path / "release", tmp_path / "user"
    old = _replace_coin_release(root, _make_item_png())
    lib = TemplateLibrary(root=root, user_root=user)
    lib.set_status("classic_cn", "item", "coin", "candidate")
    imported = _make_item_png((9, 8, 7))
    lib.add_pose("classic_cn", "item", "coin", "keep.png", imported)
    lib.set_status("classic_cn", "item", "coin", "disabled")
    assert old not in (user / "index.json").read_text(encoding="utf-8")
    _replace_coin_release(root, _make_item_png((3, 2, 1)))
    row = lib.entries("classic_cn")[0]
    assert row["status"] == "disabled"
    assert [p["name"] for p in row["poses"]] == ["keep.png"]
    path = Path(row["poses"][0]["path"])
    assert path.read_bytes() == imported
    path.write_bytes(_make_item_png())
    with pytest.raises(ValueError, match="Digest mismatch"):
        lib.entries("classic_cn")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        lib.entries("classic_cn")


@pytest.mark.parametrize("legacy", [False, True])
def test_local_evidence_cannot_authorize_replacement_image(tmp_path, legacy):
    root, user = tmp_path / "release", tmp_path / "user"
    original = _make_item_png()
    _replace_coin_release(root, original)
    lib = TemplateLibrary(root=root, user_root=user)
    lib.set_status("mscw", "item", "coin", "verified", evidence="sample 1")
    _replace_coin_release(root, original, name="renamed.png")
    assert lib.entries("mscw")[0]["status"] == "verified"
    if legacy:
        index = user / "index.json"
        doc = json.loads(index.read_text(encoding="utf-8"))
        del doc["entries"][0]["profiles"]["mscw"]["verified_sha256"]
        index.write_text(json.dumps(doc), encoding="utf-8")
    replacement = _replace_coin_release(root, _make_item_png((8, 7, 6)))
    row = TemplateLibrary(root=root, user_root=user).entries("mscw")[0]
    assert row["status"] == "candidate" and row["evidence"] == ""
    assert [p["sha256"] for p in row["poses"]] == [replacement]
    lib.set_status("mscw", "item", "coin", "verified", evidence="sample 2")
    assert lib.entries("mscw")[0]["evidence"] == "sample 2"


def test_security_validation_traversal_symlinks_digest_and_limits(tmp_path, monkeypatch):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)
    item_png = _make_item_png((12, 34, 56))
    sha = hashlib.sha256(item_png).hexdigest()

    # Path traversal and invalid identifiers rejected.
    with pytest.raises(ValueError):
        lib.entries("../etc")
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "item", "../bad", "a.png", item_png)
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "item", "ok_id", "../a.png", item_png)
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "item", "ok_id", "sub/a.png", item_png)
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "item", "ok_id", "sub\\a.png", item_png)
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "item", "ok_id", "evil.py", item_png)
    with pytest.raises(ValueError):
        lib.add_pose("mscw", "weapon", "ok_id", "a.png", item_png)
    with pytest.raises(ValueError):
        lib.set_status("mscw", "item", "missing", "disabled")
    with pytest.raises(ValueError):
        TemplateLibrary(root=root, user_root=root).add_pose("mscw", "item", "a", "a.png", item_png)

    # Trailing bytes after IEND and corrupted/non-PNG rejected.
    with pytest.raises(ValueError, match="trailing"):
        lib.add_pose("mscw", "item", "polyglot", "p.png", item_png + b"#!/bin/sh\n")
    with pytest.raises(ValueError, match="PNG"):
        lib.add_pose("mscw", "item", "badpng", "b.png", b"not a png")
    with pytest.raises(ValueError, match="dimensions"):
        lib.add_pose("mscw", "item", "huge", "h.png", _make_oversized_header_png(4096, 4096))

    # Bounded size limit rejected.
    monkeypatch.setattr(tl, "MAX_PNG_BYTES", 32)
    with pytest.raises(ValueError, match="maximum size"):
        lib.add_pose("mscw", "item", "big", "b.png", item_png)
    monkeypatch.setattr(tl, "MAX_PNG_BYTES", 4 * 1024 * 1024)

    # Valid entry, then tamper digest, executable bit, and symlink checks.
    row = lib.add_pose("mscw", "item", "gem", "gem.png", item_png)
    obj_path = Path(row["poses"][0]["path"])

    # Executable user asset rejected on POSIX.
    if os.name == "posix":
        os.chmod(obj_path, 0o755)
        with pytest.raises(ValueError, match="executable"):
            lib.entries("mscw")
        os.chmod(obj_path, 0o644)

    # Tampered bytes rejected by sha256 verification.
    obj_path.write_bytes(_make_item_png((99, 88, 77)))
    with pytest.raises(ValueError, match="Digest mismatch"):
        lib.entries("mscw")

    # Symlink inside objects/ rejected.
    outside = tmp_path / "outside.png"
    outside.write_bytes(item_png)
    obj_path.unlink()
    try:
        os.symlink(outside, obj_path)
    except OSError:
        pytest.skip("symlinks unavailable in test environment")
    with pytest.raises(ValueError, match="Symlink"):
        lib.entries("mscw")

    # Missing object file raises FileNotFoundError (subclass of OSError).
    obj_path.unlink()
    with pytest.raises(FileNotFoundError):
        lib.entries("mscw")

    # Restore valid object and verify IO cap enforcement.
    obj_path.write_bytes(item_png)
    assert lib.entries("mscw")[0]["poses"][0]["sha256"] == sha
    monkeypatch.setattr(tl, "MAX_TOTAL_OBJECT_READ_BYTES", 10)
    with pytest.raises(ValueError, match="bounded IO"):
        lib.entries("mscw")


def test_corrupted_index_and_verified_without_evidence_rejected(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    root.mkdir()
    (root / "index.json").write_text("{not valid json", encoding="utf-8")
    lib = TemplateLibrary(root=root, user_root=user_root)
    with pytest.raises(ValueError, match="Invalid JSON"):
        lib.entries("mscw")

    item_png = _make_item_png()
    sha = hashlib.sha256(item_png).hexdigest()
    _write_release_library(
        root,
        [
            {
                "kind": "item",
                "id": "bad_verified",
                "name": "Bad",
                "profiles": {
                    "mscw": {
                        "status": "verified",
                        "evidence": "",
                        "poses": [{"sha256": sha, "name": "a.png"}],
                    }
                },
            }
        ],
        {sha: item_png},
    )
    with pytest.raises(ValueError, match="evidence"):
        lib.entries("mscw")


def test_upgrade_does_not_shadow_with_colliding_user_pose_name(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)

    user_png = _make_item_png((10, 20, 30))
    rel_png = _make_item_png((40, 50, 60))
    sha_u = hashlib.sha256(user_png).hexdigest()
    sha_r = hashlib.sha256(rel_png).hexdigest()

    lib.add_pose("mscw", "item", "scroll", "scroll.png", user_png)
    _write_release_library(
        root,
        [
            {
                "kind": "item",
                "id": "scroll",
                "name": "卷轴",
                "profiles": {
                    "mscw": {
                        "status": "candidate",
                        "evidence": "",
                        "poses": [{"sha256": sha_r, "name": "scroll.png"}],
                    }
                },
            }
        ],
        {sha_r: rel_png},
    )

    row = lib.entries("mscw")[0]
    assert [p["sha256"] for p in row["poses"]] == [sha_r, sha_u]
    assert [p["name"] for p in row["poses"]] == ["scroll.png", "scroll_2.png"]


def test_local_verified_entry_downgrades_when_adding_new_pose(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)

    png1 = _make_item_png((10, 20, 30))
    png2 = _make_item_png((40, 50, 60))
    lib.add_pose("mscw", "item", "ore", "ore_1.png", png1)
    lib.set_status("mscw", "item", "ore", "verified", evidence="manual check 1")
    assert lib.entries("mscw")[0]["status"] == "verified"

    updated = lib.add_pose("mscw", "item", "ore", "ore_2.png", png2)
    assert updated["status"] == "candidate"
    assert updated["evidence"] == ""
    assert len(updated["poses"]) == 2


def test_mscw_classic_profile_yaml_background_bgr(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    lib = TemplateLibrary(root=root, user_root=user_root)

    raw_png = _make_monster_png(fg_bgr=(120, 60, 30), transparent_bgr=(0, 0, 0))
    row = lib.add_pose("mscw_classic", "monster", "demo_mob", "demo.png", raw_png)
    decoded = cv2.imread(row["poses"][0]["path"], cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert np.all(decoded[decoded[:, :, 3] == 0, :3] == np.asarray([0, 255, 0], dtype=np.uint8))


def test_strict_index_schema_and_symlink_dir_rejected(tmp_path):
    root = tmp_path / "release"
    user_root = tmp_path / "user"
    root.mkdir()
    lib = TemplateLibrary(root=root, user_root=user_root)

    bad_docs = [
        {"version": 2, "entries": []},
        {"version": 1, "entries": [], "unexpected": True},
        {"version": 1, "entries": [], "background_bgr": [True, 0, 0]},
        {
            "version": 1,
            "entries": [
                {"kind": "item", "id": "dup", "name": "A", "profiles": {}},
                {"kind": "item", "id": "dup", "name": "B", "profiles": {}},
            ],
        },
        {
            "version": 1,
            "entries": [
                {
                    "kind": "item",
                    "id": "upper_sha",
                    "name": "A",
                    "profiles": {
                        "mscw": {
                            "status": "candidate",
                            "evidence": "",
                            "poses": [{"sha256": "A" * 64, "name": "a.png"}],
                        }
                    },
                }
            ],
        },
    ]
    for doc in bad_docs:
        (root / "index.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError):
            lib.entries("mscw")

    # Symlinked user_root/objects directory must be rejected.
    (root / "index.json").unlink()
    outside_dir = tmp_path / "outside_objs"
    outside_dir.mkdir()
    user_root.mkdir()
    try:
        os.symlink(outside_dir, user_root / "objects")
    except OSError:
        pytest.skip("symlinks unavailable in test environment")
    with pytest.raises(ValueError, match="Symlink"):
        lib.add_pose("mscw", "item", "gem", "gem.png", _make_item_png())
