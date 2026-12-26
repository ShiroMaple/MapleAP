"""The bundled archive must reproduce the V0.12.6 allowlist without user files."""
from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

from src.vision.mob_templates import TemplateProbe, pose_directory
from tools import trial_v126, trial_v127

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def detection():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return profile["vision"]["detection"]


def test_archive_integrity_and_isolation(detection):
    verified = pose_directory(detection["sample_studio"]["directory"])
    root = verified.parent
    catalog = json.loads((root / "catalog.json").read_text())
    assert len(catalog) == len({entry["id"] for entry in catalog}) == 58
    archived = set()
    for entry in catalog:
        folder = root / entry["group"] / entry["id"]
        assert entry["group"] in ("verified", "candidates")
        files = sorted(folder.glob("*.png"))
        assert len(files) == entry["files"] > 0
        digest = sha256()
        for path in files:
            assert path.relative_to(root).as_posix().isascii() and not path.is_symlink()
            digest.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
        assert digest.hexdigest() == entry["sha256"]
        archived.update(files)
    assert len(archived) == 694
    assert archived == set(root.glob("*/*/*.png"))
    enabled = detection["template_benchmark"]["folders"]
    assert set(enabled.values()) == {e["id"] for e in catalog if e["group"] == "verified"}
    assert verified == root / "verified"


def test_live_without_downloads(monkeypatch, tmp_path, detection):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # A same-named directory under cwd must not shadow bundled resources.
    Path(detection["sample_studio"]["directory"]).mkdir(parents=True)
    probe = TemplateProbe.for_live(detection)
    assert probe.identity["files"] == 64
    assert probe.identity["tested_unique"] == 51
    assert len(probe.poses) == 102
    assert list(dict.fromkeys(p[0] for p in probe.poses)) == [
        "stump", "octopus", "red_snail", "slime", "green_mushroom",
        "orange_mushroom", "blue_snail", "shroom",
    ]
    assert trial_v127.BundledPlatform.step is trial_v126.CrowdPlatform.step
    assert trial_v127.variant()[1].func is trial_v126.CrowdExecutor


def test_missing_live_species_is_reported(detection, tmp_path):
    detection["sample_studio"]["directory"] = str(tmp_path)
    with pytest.raises(ValueError, match="Missing monster templates.*green_mushroom"):
        TemplateProbe.for_live(detection)


def test_flight_pose_mirrors_and_requires_gold(detection):
    import cv2
    import numpy as np

    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.poses if p[0] == "golden_stirge"]
    assert len(poses) == 2 and "golden_stirge" in probe.candidate_species
    sprite = cv2.imread(str(root/"candidates"/"golden_stirge"/"flight.png"), cv2.IMREAD_UNCHANGED)
    image = np.where(sprite[:, :, 3:] > 0, sprite[:, :, :3], 0)
    both = np.hstack([image, image[:, ::-1]])
    hits, weak = probe.match_poses(both, poses, .4)
    assert len(hits) == 2 and {h["mirrored"] for h in hits} == {True, False}
    assert not weak
    assert probe.match_poses(both, poses, .4, min_bottom=len(both)+1) == ([], [])
    gray = cv2.cvtColor(both, cv2.COLOR_BGR2GRAY)
    assert probe.match_poses(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), poses, .4) == ([], [])


def test_stone_mask_candidate_needs_cyan_and_supports_both_directions(detection):
    import cv2
    import numpy as np

    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.poses if p[0] == "stone_mask"]
    assert len(poses) == 4 and "stone_mask" in probe.candidate_species
    for path in (root / "candidates" / "stone_mask").glob("*.png"):
        sprite = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        image = np.where(sprite[:, :, 3:] > 0, sprite[:, :, :3], 0)
        pair = np.hstack([image, image[:, ::-1]])
        hits, _ = probe.match_poses(pair, poses, .55)
        assert len(hits) == 2 and {h["mirrored"] for h in hits} == {True, False}
        gray = cv2.cvtColor(pair, cv2.COLOR_BGR2GRAY)
        assert not probe.match_poses(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), poses, .55)[0]


def test_echopus_face_is_candidate_only_and_needs_blue(detection):
    import cv2
    import numpy as np

    root = pose_directory(detection["sample_studio"]["directory"]).parent
    assert not any(p[0] == "echopus" for p in TemplateProbe.for_live(detection).poses)
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.poses if p[0] == "echopus"]
    assert len(poses) == 10 and "echopus" in probe.candidate_species
    sprite = cv2.imread(str(root / "candidates/echopus/face_636.png"), cv2.IMREAD_UNCHANGED)
    face = np.where(sprite[:, :, 3:] > 0, sprite[:, :, :3], 0)
    pair = np.hstack([face, face[:, ::-1]])
    hits, _ = probe.match_poses(pair, poses, .4)
    assert len(hits) == 2 and {h["mirrored"] for h in hits} == {False, True}
    gray = cv2.cvtColor(pair, cv2.COLOR_BGR2GRAY)
    assert not probe.match_poses(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), poses, .4)[0]
    for path in (root / "verified/octopus").glob("*.png"):
        assert not probe.match_poses(cv2.imread(str(path)), poses, .4)[0]


def test_echopus_local_capture(detection):
    import cv2

    path = ROOT / "tests/fixtures/recordings_assassin/run_20261223_010442/final.jpg"
    if not path.is_file():
        pytest.skip("Private Echopus capture unavailable")
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    image = cv2.imread(str(path))
    hits, _ = probe.match_poses(image, probe.poses, .4)
    assert any(h["species"] == "echopus" and h["box"] == [235, 273, 289, 359] for h in hits)


def test_echopus_reaches_first_candidate_batch_and_generalizes(detection):
    import cv2
    import numpy as np

    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    batch = probe.candidates[:probe.settings["candidate_batch"]]
    poses = [p for p in batch if p[0] == "echopus"]
    assert len(poses) == 10
    assert sum(p[0] == "fire_boar" for p in batch) == 20
    for file in (root / "candidates/echopus").glob("*.png"):
        sprite = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        frame = np.where(sprite[:, :, 3:] > 0, sprite[:, :, :3], 37)
        for image in (frame, cv2.flip(frame, 1)):
            hits, _ = probe.match_poses(image, poses, .4)
            assert len(hits) == 1 and hits[0]["score"] >= probe.settings["candidate_min_fraction"]


@pytest.mark.parametrize("record,frame,centers", [
    ("011532", 1, [83, 370, 572]),
    ("012007", 79, [232, 614]),
    ("012007", 1418, [481]),
    ("012007", 820, []),
])
def test_echopus_independent_frames(detection, record, frame, centers):
    import cv2

    path = ROOT / f"tests/fixtures/recordings_assassin/record_20261223_{record}/{frame}.jpg"
    if not path.is_file():
        pytest.skip("Private test frame unavailable")
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.candidates[:probe.settings["candidate_batch"]] if p[0] == "echopus"]
    hits, _ = probe.match_poses(cv2.imread(str(path)), poses, .4)
    if not centers:
        assert not hits
    for x in centers:
        assert any(abs((l+r)/2-x) < 12 and abs(b-360) < 10 for l, _, r, b in (h["box"] for h in hits))


@pytest.mark.parametrize("species,count", [("rafflesia", 10), ("duskmander", 6)])
def test_opt_in_first_batch_and_color_gate(detection, species, count):
    import cv2
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    assert not any(p[0] == species for p in TemplateProbe.for_live(detection).poses)
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.candidates[:probe.settings["candidate_batch"]] if p[0] == species]
    assert len(poses) == count
    for path in (root / "candidates" / species).glob("*.png"):
        sprite = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        img = sprite[:, :, :3].copy()
        img[sprite[:, :, 3] == 0] = (14, 16, 18)
        for flip in (False, True):
            hits, _ = probe.match_poses(cv2.flip(img, 1) if flip else img, poses, probe.settings["min_fraction"])
            assert len(hits) == 1
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        assert not probe.match_poses(gray, poses, probe.settings["min_fraction"])[0]


def test_rafflesia_independent_foreground(detection):
    import cv2
    path = ROOT / "tests/fixtures/recordings_assassin/record_20261224_222813/1.jpg"
    if not path.exists():
        pytest.skip("Optional Rotting Shaft recording")
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.candidates if p[0] == "rafflesia"]
    hits, _ = probe.match_poses(cv2.imread(str(path)), poses, probe.settings["min_fraction"])
    for x, y in [(610, 357), (686, 357), (1002, 357), (1120, 357), (490, 657), (970, 657)]:
        assert any(abs((a+c)/2-x) < 33 and abs(d-y) < 10 for a,b,c,d in (h["box"] for h in hits))


def test_duskmander_independent_forbidden_entrance(detection):
    import cv2
    path = ROOT / "tests/fixtures/recordings_assassin/norecord_20261225_115905/final.jpg"
    if not path.exists():
        pytest.skip("Private Duskmander capture unavailable")
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root / "candidates")))
    poses = [p for p in probe.candidates if p[0] == "duskmander"]
    assert len(poses) == 12
    hits, _ = probe.match_poses(cv2.imread(str(path)), poses, probe.settings["min_fraction"])
    for x, y in [(510, 442), (1270, 615)]:
        assert any(abs((l+r)/2-x) < 12 and abs(b-y) < 12 for l, _, r, b in (h["box"] for h in hits))
