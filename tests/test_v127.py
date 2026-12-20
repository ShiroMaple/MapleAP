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
    profile = yaml.safe_load((ROOT / "config/profiles/mscw_classic.yaml").read_text())
    return profile["vision"]["detection"]


def test_archive_integrity_and_isolation(detection):
    verified = pose_directory(detection["sample_studio"]["directory"])
    root = verified.parent
    catalog = json.loads((root / "catalog.json").read_text())
    assert len(catalog) == len({entry["id"] for entry in catalog}) == 53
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
    assert len(archived) == 675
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
