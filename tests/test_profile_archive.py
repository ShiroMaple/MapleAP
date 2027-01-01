"""Private-profile migration fixtures. All files live under tmp_path."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import struct
from types import SimpleNamespace
import zipfile
import zlib

import pytest

from src.core import profile_archive as pa
from src.core.profile_archive import ArchiveError, ProfileArchive


def save(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return path


def digest(data):
    return sha256(data).hexdigest()


def identity(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def png(color=False):
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name+body))

    header = struct.pack(">IIBBBBB", 2, 2, 8, 2 if color else 0, 0, 0, 0)
    scan = b"\x00" + b"\x00\xff"*(3 if color else 1)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(scan*2)) + chunk(b"IEND", b""))


def portrait(root):
    profile, job, name = "mscw_classic", "test_job", "Fixture"
    who = "local_"+identity([profile, job, name])[:32]
    images = {role: png(role.startswith("view_"))
              for role in ("left", "right", "back", "plate", "view_left", "view_right", "view_back")}
    hashes = {role: digest(data) for role, data in images.items()}
    revision = identity(hashes)[:24]
    base = f"config/local_characters/{profile}/{who}/"
    save(root, base+"current", revision.encode())
    for role, data in images.items():
        save(root, base+revision+"/"+role+".png", data)
    save(root, base+revision+"/manifest.json", dict(version=1, name=name, profile=profile, job=job, files=hashes))
    return who


def bounds(root, who, y, *, profile="mscw_classic", paired=False):
    def slug(text):
        return text[:32]+"_"+digest(text.encode())[:12]

    raw = struct.pack("<4f", 1., 2., 3., 4.)
    signature = base64.b64encode(zlib.compress(raw)).decode()
    frame = dict(left=2, right=20, y=y, tolerance=1, patrol_left=4, patrol_right=18, height_tolerance=2)
    folder = f"config/maps/patrol_bounds/{slug(profile)}/{slug(who)}/"
    if paired:
        folder += "paired/"
        doc = dict(signature=signature, shape=[2, 2], pair=dict(
            upper=dict(frame, y=10), lower=dict(frame, y=24), rope_x=10))
        y = 0
    else:
        doc = dict(profile=profile, character=who, version=1, bounds=frame,
                   crop_size=[45, 32], signature_dtype="float32", signature_shape=[2, 2],
                   signature=signature, signature_sha256=digest(raw))
    return save(root, folder+f"map_32x45_{digest(raw)[:12]}_y{y*10}.json", doc)


def test_scrolling_map_keeps_only_verified_profile_features(tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.minimap_reference import encode_reference

    path = bounds(tmp_path/"old", "Alice", 18)
    doc = json.loads(path.read_bytes())
    cfg = dict(widget_size=doc["crop_size"][::-1], terrain_box=[1, 1, 18, 13],
               title_sha256=doc["signature_sha256"])
    monkeypatch.setattr(config, "profile_data", lambda name: {"vision": {"minimap": {"horizontal_scroll": cfg}}})
    doc["terrain"] = encode_reference(cfg, bytes(range(18*13)))
    path.write_text(json.dumps(doc), encoding="utf8")
    store = ProfileArchive(tmp_path/"new")
    assert store.apply(tmp_path/"old")["written"] == 1
    assert (tmp_path/"new"/path.relative_to(tmp_path/"old")).read_bytes() == path.read_bytes()
    for bad in (None, dict(doc["terrain"], sha256="0"*64), encode_reference(cfg, b"x"),
                dict(doc["terrain"], extra_path="arbitrary")):
        path.write_text(json.dumps(dict(doc, terrain=bad)), encoding="utf8")
        with pytest.raises(ArchiveError):
            store.preview(tmp_path/"old")


def test_replaced_bound_keeps_its_old_filename_but_is_still_character_scoped(tmp_path):
    old, new = tmp_path/"old", tmp_path/"new"
    path = bounds(old, "Alice", 18)
    doc = json.loads(path.read_bytes())
    # save_bounds(replace_current=True) updates both signature and baseline Y
    # while retaining the path of the equivalent saved platform.
    raw = struct.pack("<4f", 1.01, 2., 3., 4.)
    doc.update(signature=base64.b64encode(zlib.compress(raw)).decode(),
               signature_sha256=digest(raw), updated_at=1.5)
    doc["bounds"]["y"] = 18.5
    path.write_text(json.dumps(doc), encoding="utf8")
    other = bounds(new, "Bob", 18)
    original = other.read_bytes()
    store = ProfileArchive(new)
    plan = store.preview(old)
    assert plan["files"] == 1 and not plan["conflicts"]
    assert store.apply(old, token=plan["token"])["written"] == 1
    assert (new / path.relative_to(old)).read_bytes() == path.read_bytes()
    assert other.read_bytes() == original
    backup = tmp_path/"redrawn.zip"
    store.export(backup)
    assert ProfileArchive(tmp_path/"restored").apply(backup)["written"] == 2


@pytest.mark.parametrize("kind", ["digest", "paired", "character", "width", "height", "time"])
def test_redrawn_map_rejects_corrupt_or_wrong_character_records(tmp_path, kind):
    old = tmp_path/"old"
    path = bounds(old, "Alice", 18, paired=kind == "paired")
    doc = json.loads(path.read_bytes())
    if kind in ("paired", "digest"):
        doc["signature"] = base64.b64encode(zlib.compress(struct.pack("<4f", 1., 2., 3., 5.))).decode()
    elif kind == "character":
        doc["character"] = "Bob"
    elif kind == "width":
        doc["bounds"]["right"] = 35
    elif kind == "height":
        doc["bounds"]["y"] = 50
    else:
        doc["updated_at"] = "invalid"
    path.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ArchiveError):
        ProfileArchive(tmp_path/"new").preview(old)


def test_old_portable_directory_and_private_zip_roundtrip(tmp_path):
    old, new = tmp_path/"旧程序", tmp_path/"新 程序"
    who = portrait(old)
    for y in (9, 18, 27):
        bounds(old, who, y)
    save(old, pa._PREFS, dict(version=1, common={"seconds": 120}, clients={}, characters={}))
    original = {p.relative_to(old).as_posix(): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    assert len(original) == 13
    for other in ("MSAP.exe", "config/config_user.yaml", "config/profiles/mscw.yaml",
                  "config/performance.json", "config/observation.json", "logs/log.txt", "build/trial.json",
                  "screenshots/private.png", "assets/manifest.json", "profile_backups/private.zip"):
        save(old, other, b"private")
    store = ProfileArchive(new)
    plan = store.preview(old)
    assert plan["files"] == len(plan["new"]) == 13 and plan["characters"] == 1
    assert plan["profiles"] == ["mscw_classic"] and not new.exists()
    result = store.apply(old, token=plan["token"])
    assert result["written"] == 13 and Path(result["backup"]) == store.latest_backup()
    assert {p.relative_to(new).as_posix(): p.read_bytes() for p in (new/"config").rglob("*") if p.is_file()} == original
    assert store.apply(old)["written"] == 0
    output = tmp_path/"用户备份.zip"
    assert store.export(output)["files"] == 13
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == set(original) | {pa._MANIFEST}
    with pytest.raises(ArchiveError):
        store.export(output)
    third = ProfileArchive(tmp_path/"third")
    assert third.apply(output)["written"] == 13
    assert third.preview(old/"config")["unchanged"] == sorted(original)


def test_conflict_requires_explicit_overwrite_and_keeps_other_versions(tmp_path):
    old, new = tmp_path/"old", tmp_path/"new"
    key = "mscw:example:avatar"
    src = save(old, pa._PREFS, dict(version=1, common={"seconds": 30}, characters={
        key: {"layouts": {"classic": {"attack_binding": "A"}}, "same": {"platform_atlas": "Z:/private.json"}}}))
    dst = save(new, pa._PREFS, dict(version=1, common={"seconds": 60}, characters={
        key: {"layouts": {"modern": {"attack_binding": "B"}}}, "classic_cn:other:role": {"hp_pct": 60}}))
    original = dst.read_bytes()
    store = ProfileArchive(new)
    plan = store.preview(old)
    assert plan["conflicts"] == [pa._PREFS]
    assert store.apply(old)["skipped"] == 1 and dst.read_bytes() == original
    assert store.latest_backup() is None
    result = store.apply(old, overwrite=True, token=plan["token"])
    current = json.loads(dst.read_bytes())
    assert current["common"]["seconds"] == 30 and len(current["characters"]) == 2
    assert set(current["characters"][key]["layouts"]) == {"classic", "modern"}
    assert "private" not in dst.read_text() and "private" in src.read_text()
    backup = store.latest_backup()
    assert store.preview(old)["unchanged"] == [pa._PREFS]
    assert store.apply(old, overwrite=True)["written"] == 0 and store.latest_backup() == backup
    assert store.restore(result["backup"], token=store.preview(backup)["token"])["written"] == 1
    assert dst.read_bytes() == original
    assert store.restore()["written"] == 1 and json.loads(dst.read_bytes()) == current


def test_preview_binds_source_and_destination_and_undo_only_removes_unchanged_additions(tmp_path):
    old, new = tmp_path/"old", tmp_path/"new"
    src = save(old, pa._APPEARANCE, {"skin": "pixel"})
    store = ProfileArchive(new)
    token = store.preview(old)["token"]
    src.write_text('{"skin":"standard"}', encoding="utf8")
    with pytest.raises(ArchiveError):
        store.apply(old, token=token)
    token = store.preview(old)["token"]
    save(new, pa._CLASSIC, {"version": 1, "hp_pct": 55})
    with pytest.raises(ArchiveError):
        store.apply(old, token=token)
    report = store.apply(old)
    path = new/pa._APPEARANCE
    assert store.preview(report["backup"])["remove"] == [pa._APPEARANCE]
    path.write_text('{"skin":"pixel"}', encoding="utf8")
    with pytest.raises(ArchiveError):
        store.restore()
    path.write_bytes(src.read_bytes())
    assert store.restore()["removed"] == 1 and not path.exists()
    assert (new/pa._CLASSIC).exists()


def test_mid_write_failure_reverts_overwrite_and_addition(tmp_path, monkeypatch):
    old, new = tmp_path/"old", tmp_path/"new"
    save(old, pa._CLASSIC, dict(version=1, hp_pct=55))
    save(old, pa._PREFS, dict(version=1))
    save(old, pa._APPEARANCE, dict(skin="pixel"))
    target = save(new, pa._APPEARANCE, dict(skin="standard"))
    original = target.read_bytes()
    replace = pa._replace

    def broken(destination, previous, content):
        if destination == new / pa._PREFS:
            raise PermissionError("blocked")
        return replace(destination, previous, content)

    monkeypatch.setattr(pa, "_replace", broken)
    with pytest.raises(ArchiveError, match="撤回"):
        ProfileArchive(new).apply(old, overwrite=True)
    assert target.read_bytes() == original
    assert not (new/pa._CLASSIC).exists() and not (new/pa._PREFS).exists()
    assert ProfileArchive(new).latest_backup().is_file()


def test_pair_draft_and_template_references_are_version_checked(tmp_path):
    old = tmp_path/"old"
    bounds(old, "fixture", 10, paired=True)
    bounds(old, "other", 18, profile="classic_cn")
    who = dict(version="mscw", job="Example", name="Fixture")
    uid = digest(json.dumps(who, sort_keys=True).encode())
    draft = save(old, f"config/characters/{uid}.json",
                 dict(identity=who, calibration="pending", layouts={"modern":{"jump":"X"}}))
    image = png(True)
    sha = digest(image)
    obj = save(old, f"config/local_templates/objects/{sha}.png", image)
    entry = dict(id="sample", kind="item", name="Fixture", profiles={"mscw": {"status": "candidate",
                 "poses": [{"sha256": sha, "name": "idle.png", "origin": "local"}]}})
    save(old, pa._INDEX, dict(version=1, entries=[entry]))
    store = ProfileArchive(tmp_path/"new")
    assert store.preview(old)["files"] == 5
    draft.write_text('{"calibration":"verified"}', encoding="utf8")
    with pytest.raises(ArchiveError):
        store.preview(old)
    draft.unlink()
    obj.unlink()
    with pytest.raises(ArchiveError):
        store.preview(old)


@pytest.mark.parametrize("kind", ["identity", "profile", "image", "map", "layout", "json", "schema"])
def test_untrusted_data_cannot_change_calibration_or_escape_its_profile(tmp_path, kind):
    old = tmp_path/"old"
    who = portrait(old)
    manifest = next(old.rglob("manifest.json"))
    if kind in ("identity", "profile"):
        doc = json.loads(manifest.read_bytes())
        doc["name" if kind == "identity" else "profile"] = "other"
        manifest.write_text(json.dumps(doc), encoding="utf8")
    elif kind == "image":
        next(old.rglob("back.png")).write_bytes(b"not a png")
    elif kind == "map":
        path = bounds(old, who, 18)
        doc = json.loads(path.read_bytes())
        doc["profile"] = "classic_cn"
        path.write_text(json.dumps(doc), encoding="utf8")
    elif kind == "layout":
        save(old, pa._PREFS, dict(version=1, characters={"classic_cn:j:c":{"layouts":{"mscw_classic":{}}}}))
    elif kind == "json":
        save(old, pa._PREFS, b'{"version":2,"version":1}')
    else:
        save(old, pa._PREFS, {"version": 999})
    with pytest.raises(ArchiveError):
        ProfileArchive(tmp_path/"new").apply(old)
    assert not (tmp_path/"new").exists()


@pytest.mark.parametrize("name", ["../escape", "/config/appearance.json", r"config\appearance.json",
                                 "config/../config/appearance.json", "config/appearance.json:stream",
                                 "config/config_user.yaml", "Config/appearance.json",
                                 "link", "corrupt", "over_limit", "external_rollback"])
def test_untrusted_zip_entries_rejected_before_writing(tmp_path, monkeypatch, name):
    old = tmp_path/"old"
    save(old, pa._APPEARANCE, {"mode":"dark"})
    original = tmp_path/"source.zip"
    ProfileArchive(old).export(original)
    with zipfile.ZipFile(original) as z:
        manifest = json.loads(z.read(pa._MANIFEST))
        payload = z.read(pa._APPEARANCE)
    bad = tmp_path/"changed.zip"
    with zipfile.ZipFile(bad, "w") as z:
        if name == "external_rollback":
            manifest.update(kind="rollback", after={pa._APPEARANCE: digest(payload)})
        elif name == "over_limit":
            monkeypatch.setattr(pa, "_JSON", 2)
        elif name == "corrupt":
            payload = b"{}"
        elif name == "link":
            info = zipfile.ZipInfo(pa._APPEARANCE)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, payload)
        else:
            # ZipInfo normalizes backslashes on Windows. Encode the raw name
            # after writing so the central and local headers exercise that case.
            z.writestr(name.replace("\\", "@"), b"evil")
        if name != "link":
            z.writestr(pa._APPEARANCE, payload)
        z.writestr(pa._MANIFEST, json.dumps(manifest))
    if "\\" in name:
        bad.write_bytes(bad.read_bytes().replace(name.replace("\\", "@").encode(), name.encode()))
    with pytest.raises(ArchiveError):
        ProfileArchive(tmp_path/"new").preview(bad)
    assert not (tmp_path/"new").exists()


def test_reject_hardlinks_and_reparse_points_on_both_sides(tmp_path, monkeypatch):
    old, new = tmp_path/"old", tmp_path/"new"
    hidden = save(tmp_path, "outside", b"{}")
    (old/"config").mkdir(parents=True)
    os.link(hidden, old/pa._APPEARANCE)
    store = ProfileArchive(new)
    with pytest.raises(ArchiveError):
        store.preview(old)
    (old/pa._APPEARANCE).unlink()
    save(old, pa._APPEARANCE, {"mode":"system"})
    lstat = Path.lstat
    (new/"config").mkdir(parents=True)
    for blocked in (old/"config", new/"config"):
        def fake(path, *, target=blocked):
            if path == target:
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", fake)
        with pytest.raises(ArchiveError):
            store.apply(old)
    assert not (new/pa._APPEARANCE).exists()


@pytest.mark.parametrize("part", ["file:stream", "NUL.zip", "CoM1", "config.", "config ", ".."])
def test_windows_aliases_rejected_before_disk_access(tmp_path, monkeypatch, part):
    monkeypatch.setattr(pa, "_checked", lambda *_: pytest.fail("unexpected filesystem lookup"))
    with pytest.raises(ArchiveError):
        ProfileArchive(tmp_path/part/"old")


def test_zip_directory_bounds_before_zipfile_allocation(tmp_path, monkeypatch):
    root = tmp_path / "live"
    save(root, pa._APPEARANCE, dict(mode="light"))
    store = ProfileArchive(root)
    archive = tmp_path / "backup.zip"
    store.export(archive)
    data = bytearray(archive.read_bytes())
    struct.pack_into("<HH", data, len(data)-14, 5000, 5000)
    archive.write_bytes(data)
    monkeypatch.setattr(pa.zipfile, "ZipFile", lambda *_: pytest.fail("oversize archive opened"))
    with pytest.raises(ArchiveError):
        store.preview(archive)


def test_partial_rollback_warns_host_and_retains_usable_backup(tmp_path, monkeypatch):
    source, target = tmp_path/"old", tmp_path/"live"
    save(source, pa._APPEARANCE, dict(mode="dark"))
    save(source, pa._CLASSIC, dict(version=1))
    original = save(target, pa._APPEARANCE, dict(mode="light")).read_bytes()
    store = ProfileArchive(target)
    replace = pa._replace

    def locked(path, old, new):
        if path == target/pa._CLASSIC or new == original:
            raise PermissionError("locked")
        replace(path, old, new)

    with monkeypatch.context() as patch:
        patch.setattr(pa, "_replace", locked)
        with pytest.raises(ArchiveError) as exc:
            store.apply(source, overwrite=True)
        assert exc.value.changed and exc.value.reason == "failed"
    assert store.restore()["written"] == 1
    assert (target/pa._APPEARANCE).read_bytes() == original


def test_legacy_partial_files_preserve_unspecified_preferences_and_repeat_cleanly(tmp_path):
    source, target = tmp_path/"old", tmp_path/"live"
    save(source, pa._APPEARANCE, dict(mode="dark"))
    save(source, pa._CLASSIC, dict(version=1, hp_pct=62))
    save(target, pa._APPEARANCE, dict(mode="light", compact=True))
    save(target, pa._CLASSIC, dict(version=1, hp_pct=60, mp_pct=45))
    store = ProfileArchive(target)
    assert len(store.preview(source)["conflicts"]) == 2
    assert store.apply(source, overwrite=True)["written"] == 2
    assert json.loads((target/pa._APPEARANCE).read_bytes()) == dict(mode="dark", compact=True)
    assert json.loads((target/pa._CLASSIC).read_bytes()) == dict(version=1, hp_pct=62, mp_pct=45)
    assert len(store.preview(source)["unchanged"]) == 2


@pytest.fixture
def wallet_file(monkeypatch):
    """Generate connected test shapes for a legacy incomplete wallet font."""
    from src.core.config import config
    from src.earnings.wallet import _payload
    from tests.test_wallet import _legacy_profile

    installed = _legacy_profile()
    cfg = installed["earnings"]
    field = cfg["meso"]
    width = len(next(iter(field["digits"].values())))
    available = sorted(set("0123456789")-field["digits"].keys())
    assert len(available) >= 2

    def profile(name):
        assert name == "mscw_classic"
        return installed

    def make(root, *, digit=0, variant=0):
        columns = [0]*width
        columns[width//2] = (1 << field["digit_height"]) - 1
        columns[width//2-1] = 1 << variant
        columns[width//2+1] = 1 << (variant+1)
        return save(root, pa._WALLET, _payload(cfg, {available[digit]: columns}))

    monkeypatch.setattr(config, "profile_data", profile)
    return make


def test_matching_legacy_wallet_survives_import_without_replacing_stock(tmp_path):
    from src.core.config import config
    from src.earnings.wallet import _payload, load_wallet
    from tests.test_wallet import _legacy_profile, _read
    from tests.test_earnings_reader import _inventory

    profile = config.profile_data("mscw_classic")
    legacy = _legacy_profile()["earnings"]
    stock = profile["earnings"]["meso"]["digits"]
    additions = {d: stock[d] for d in stock if d not in legacy["meso"]["digits"]}
    old = tmp_path / "old"
    original = save(old, pa._WALLET, _payload(legacy, additions))
    store = ProfileArchive(tmp_path / "current")
    assert store.apply(old, include_wallet=True)["written"] == 1
    assert (store.root / pa._WALLET).read_bytes() == original.read_bytes()
    data = load_wallet(profile, root=(store.root / pa._WALLET).parent)
    assert data["digits"] == additions
    frame = _inventory(profile["earnings"], "1,345,689", offset=(-60, -52), comma_width=4)
    assert _read(profile, frame, data)["meso"] == 1345689
    data["digits"]["1"] = stock["3"]
    assert _read(profile, frame, data)["meso"] == 1345689


def report_files(root, *, profile="mscw_classic", key="a"*32, exp=15, change=30):
    from src.earnings.history import save_report, save_items
    from src.earnings.report import clean_report

    record = clean_report(dict(schema=1, profile=profile, id=key, version="0.27.0", started_at=140.,
                               mode="patrol", final=True, execute=False,
                               earnings=dict(active_sec=80., elapsed_sec=100., exp_gain=exp)))
    storage = root / pa._HISTORY_ROOT
    primary = save_report(storage, record)
    if change is not None:
        save_items(storage, record, dict(meso_change=change,
                                       drops=[dict(name="Synthetic", quantity=3, unit_price=None)]))
    return primary, primary.with_suffix(".items.json")


def test_optional_scopes_do_not_access_earnings_or_wallet_by_default(tmp_path, monkeypatch, wallet_file):
    source, target = tmp_path/"v0", tmp_path/"v1"
    save(source, pa._APPEARANCE, dict(mode="dark"))
    wallet_file(source)
    report_files(source)
    checked = pa._checked

    def guard(path):
        assert "wallet" not in path.parts and "efficiency" not in path.parts
        return checked(path)

    monkeypatch.setattr(pa, "_checked", guard)
    backup = tmp_path/"ordinary.zip"
    assert ProfileArchive(source).export(backup)["files"] == 1
    with zipfile.ZipFile(backup) as z:
        assert set(z.namelist()) == {pa._MANIFEST, pa._APPEARANCE}
    store = ProfileArchive(target)
    assert store.preview(source)["reports"] == 0
    assert store.apply(source)["written"] == 1
    assert store.restore()["removed"] == 1


def test_opt_in_wallet_and_earnings_round_trip_with_no_other_files(tmp_path, wallet_file):
    source = tmp_path/"v0"
    wallet = wallet_file(source)
    primary, items = report_files(source)
    other, _ = report_files(source, key="b"*32, profile="classic_cn", change=None)
    pref = save(source, pa._APPEARANCE, dict(mode="dark"))
    for filename in ("build/efficiency/mscw_classic/private.png", "build/efficiency/mscw_classic/trial.json",
                     "build/efficiency/unknown/"+"c"*32+".json", "config/wallet/other.json",
                     "config/profiles/mscw.yaml", "screenshots/example.png", "logs/msap.log"):
        save(source, filename, b"unrelated")
    files = {path.relative_to(source).as_posix(): path.read_bytes() for path in (wallet, primary, items, other, pref)}
    extras = dict(include_history=True, include_wallet=True)
    backup = tmp_path/"portable.zip"
    result = ProfileArchive(source).export(backup, **extras)
    assert result["wallet"] and result["reports"] == 2
    with zipfile.ZipFile(backup) as z:
        assert set(z.namelist()) == set(files) | {pa._MANIFEST}
    store = ProfileArchive(tmp_path/"v1")
    assert store.preview(backup)["files"] == 1
    assert store.preview(backup, include_wallet=True)["files"] == 2
    assert store.preview(backup, include_history=True)["files"] == 4
    plan = store.preview(backup, **extras)
    assert plan["wallet"] and plan["reports"] == 2 and plan["files"] == 5
    with pytest.raises(ArchiveError, match="变化"):
        store.apply(backup, token=plan["token"], include_history=True)
    assert not store.root.exists()
    assert store.apply(backup, token=plan["token"], **extras)["written"] == 5
    assert all((store.root/name).read_bytes() == data for name, data in files.items())
    undo = store.preview(store.latest_backup())
    assert len(undo["remove"]) == 5 and undo["reports"] == 2 and undo["wallet"]
    assert store.restore(token=undo["token"])["removed"] == 5
    assert not any((store.root/name).exists() for name in files)
    assert store.restore()["written"] == 5
    assert all((store.root/name).read_bytes() == data for name, data in files.items())


@pytest.mark.parametrize("error", ["profile", "shape", "fingerprint", "version", "unknown", "empty"])
def test_wallet_must_match_this_installed_calibration(tmp_path, wallet_file, error):
    source = tmp_path/"old"
    path = wallet_file(source)
    raw = json.loads(path.read_bytes())
    if error == "profile":
        raw["profile"] = "mscw_modern"
    elif error == "shape":
        columns = next(iter(raw["digits"].values()))
        columns[0] = True
    elif error == "fingerprint":
        raw["calibration"] = "a"*64
    elif error == "version":
        raw["version"] = True
    elif error == "unknown":
        raw["image"] = "hidden"
    else:
        raw["digits"] = {}
    path.write_text(json.dumps(raw), encoding="utf8")
    save(source, pa._PREFS, {"version": 1})
    store = ProfileArchive(tmp_path/"live")
    assert store.preview(source)["files"] == 1
    with pytest.raises(ArchiveError) as exc:
        store.apply(source, include_wallet=True)
    assert exc.value.reason == "wallet_invalid" and not store.root.exists()


def test_wallet_preserves_reviewed_labels_and_merges_only_consistent_extensions(tmp_path, wallet_file):
    source, dest = tmp_path/"old", tmp_path/"new"
    local = wallet_file(dest)
    original = local.read_bytes()
    store = ProfileArchive(dest)
    for key, variant in ((0, 1), (1, 0)):
        wallet_file(source, digit=key, variant=variant)
        plan = store.preview(source, include_wallet=True)
        assert plan["protected"] == [pa._WALLET] and not plan["conflicts"]
        assert store.apply(source, include_wallet=True, overwrite=True)["written"] == 0
        assert local.read_bytes() == original
    wallet_file(source, digit=1, variant=1)
    assert store.preview(source, include_wallet=True)["conflicts"] == [pa._WALLET]
    assert store.apply(source, include_wallet=True)["written"] == 0
    assert store.apply(source, include_wallet=True, overwrite=True)["written"] == 1
    assert len(json.loads(local.read_bytes())["digits"]) == 2
    assert store.restore()["written"] == 1 and local.read_bytes() == original


@pytest.mark.parametrize("error", ["profile", "id", "unfinished", "path", "trend", "schema", "extra",
                                  "invalid_item", "orphan", "float_bool", "duplicate"])
def test_optional_reports_are_strict_and_must_be_paired(tmp_path, error):
    source, target = tmp_path/"old", tmp_path/"new"
    primary, items = report_files(source)
    data = json.loads(primary.read_bytes())
    if error == "orphan":
        primary.unlink()
    elif error == "duplicate":
        primary.write_bytes(primary.read_bytes()[:-1] + b',"schema":1}')
    elif error == "invalid_item":
        items.write_bytes(b'{"meso_change":true}')
    else:
        if error == "profile":
            data["profile"] = "classic_cn"
        elif error == "id":
            data["id"] = "c"*32
        elif error == "unfinished":
            data["final"] = False
        elif error == "path":
            data["earnings"]["path"] = "private"
        elif error == "trend":
            data["earnings"]["trend"] = [{"t": 0}, {"t": 0}]
        elif error == "schema":
            data["schema"] = 2
        elif error == "extra":
            data["reader"]["image"] = "private"
        elif error == "float_bool":
            data["earnings"]["quality"]["meso_stale"] = 0
        primary.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ArchiveError):
        ProfileArchive(target).apply(source, include_history=True)
    assert not target.exists()


def test_same_run_id_different_primary_cannot_replace_or_receive_items(tmp_path):
    source, target = tmp_path/"old", tmp_path/"new"
    report_files(source, exp=120)
    local, companion = report_files(target, exp=88, change=None)
    original = local.read_bytes()
    store = ProfileArchive(target)
    plan = store.preview(source, include_history=True)
    assert len(plan["protected"]) == 2 and not plan["new"] and not plan["conflicts"]
    assert store.apply(source, include_history=True, overwrite=True)["skipped"] == 2
    assert not companion.exists() and local.read_bytes() == original and store.latest_backup() is None


def test_item_replacement_and_undo_require_matching_unchanged_report(tmp_path):
    source, target = tmp_path/"old", tmp_path/"new"
    _, details = report_files(source, change=70)
    local, companion = report_files(target, change=90)
    local.write_text(json.dumps(json.loads(local.read_bytes()), indent=2), encoding="utf8")
    original, previous = local.read_bytes(), companion.read_bytes()
    store = ProfileArchive(target)
    plan = store.preview(source, include_history=True)
    assert len(plan["unchanged"]) == 1 and len(plan["conflicts"]) == 1
    assert store.apply(source, include_history=True)["written"] == 0
    assert store.apply(source, include_history=True, overwrite=True, token=plan["token"])["written"] == 1
    assert local.read_bytes() == original and companion.read_bytes() == details.read_bytes()
    local.write_bytes(original+b"\n")
    with pytest.raises(ArchiveError, match="改变"):
        store.restore()
    local.write_bytes(original)
    assert store.restore()["written"] == 1 and companion.read_bytes() == previous
    assert local.read_bytes() == original


def test_undo_never_orphans_new_manual_details(tmp_path):
    source, target = tmp_path/"old", tmp_path/"new"
    primary, _ = report_files(source, change=None)
    store = ProfileArchive(target)
    assert store.apply(source, include_history=True)["written"] == 1
    dest = target / primary.relative_to(source)
    dest.with_suffix(".items.json").write_text("{}", encoding="utf8")
    with pytest.raises(ArchiveError):
        store.restore()
    assert dest.exists() and dest.with_suffix(".items.json").exists()


@pytest.mark.parametrize("what", ["count", "bytes"])
def test_history_is_bounded_and_never_silently_truncated(tmp_path, monkeypatch, what):
    source = tmp_path/"old"
    report_files(source)
    report_files(source, key="b"*32)
    save(source, pa._PREFS, {"version": 1})
    portable = tmp_path/"origin.zip"
    ProfileArchive(source).export(portable, include_history=True)
    monkeypatch.setattr(pa, "_RUN_LIMIT" if what == "count" else "_HISTORY_BYTES", 1)
    store = ProfileArchive(source)
    with pytest.raises(ArchiveError) as exc:
        store.export(tmp_path/"oversized.zip", include_history=True)
    assert exc.value.reason == "history_limit" and not (tmp_path/"oversized.zip").exists()
    assert store.export(tmp_path/"normal.zip")["files"] == 1
    with pytest.raises(ArchiveError) as exc:
        ProfileArchive(tmp_path/"new").preview(portable, include_history=True)
    assert exc.value.reason == "history_limit"


def test_activity_and_anonymous_role_keys_remain_compatible_without_extra_fields(tmp_path):
    source = tmp_path / "source"
    primary, _ = report_files(source)
    raw = json.loads(primary.read_bytes())
    raw["earnings"]["quality"].pop("meso_partial", None)
    raw.update(role_key="d"*32, activity={"version": 1, "decisions": 3})
    primary.write_text(json.dumps(raw), encoding="utf8")
    store = ProfileArchive(tmp_path/"target")
    assert store.apply(source, include_history=True)["written"] == 2
    assert (store.root/primary.relative_to(source)).read_bytes() == primary.read_bytes()
    for value in (dict(raw, role_key="RawCharacterName"),
                  dict(raw, activity={"version": 1, "path": "sensitive"})):
        primary.write_text(json.dumps(value), encoding="utf8")
        with pytest.raises(ArchiveError):
            store.preview(source, include_history=True)


def test_unknown_wallet_calibration_in_zip_does_not_block_profile_only_import(tmp_path, wallet_file, monkeypatch):
    from src.core.config import config

    source = tmp_path/"source"
    wallet_file(source)
    save(source, pa._APPEARANCE, dict(mode="dark"))
    backup = tmp_path/"backup.zip"
    ProfileArchive(source).export(backup, include_wallet=True)
    monkeypatch.setattr(config, "profile_data", lambda _: {})
    store = ProfileArchive(tmp_path/"new")
    with pytest.raises(ArchiveError):
        store.apply(backup, include_wallet=True)
    assert store.apply(backup)["written"] == 1
    assert not (store.root/pa._WALLET).exists()


def test_bad_digest_of_unselected_history_still_rejects_whole_zip(tmp_path):
    source = tmp_path/"source"
    original, tampered = tmp_path/"original.zip", tmp_path/"tampered.zip"
    report_files(source)
    save(source, pa._PREFS, dict(version=1))
    ProfileArchive(source).export(original, include_history=True)
    with zipfile.ZipFile(original) as z, zipfile.ZipFile(tampered, "w") as output:
        for name in z.namelist():
            output.writestr(name, b"{}" if name.endswith(".items.json") else z.read(name))
    store = ProfileArchive(tmp_path/"target")
    for include in (True, False):
        with pytest.raises(ArchiveError, match="摘要"):
            store.apply(tampered, include_history=include)
    assert not store.root.exists()


@pytest.mark.parametrize("phase", ["backup", "write"])
def test_concurrent_primary_drift_never_leaves_an_imported_settlement(tmp_path, monkeypatch, phase):
    source, target = tmp_path/"src", tmp_path/"dst"
    report_files(source, change=300)
    local, items = report_files(target, change=10)
    original = items.read_bytes()
    changed = local.read_bytes()+b"\n"
    save_backup = pa._save
    write_file = pa._replace

    def backup(*args):
        save_backup(*args)
        if phase == "backup":
            local.write_bytes(changed)

    def write(path, old, new):
        write_file(path, old, new)
        if phase == "write" and path == items and new != original:
            local.write_bytes(changed)

    monkeypatch.setattr(pa, "_save", backup)
    monkeypatch.setattr(pa, "_replace", write)
    with pytest.raises(ArchiveError):
        ProfileArchive(target).apply(source, include_history=True, overwrite=True)
    assert items.read_bytes() == original and local.read_bytes() == changed
