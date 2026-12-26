"""No live client or untracked images required except for the historical replay."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.audit_monster_evidence import EVIDENCE, ROOT, audit, load_detection
from src.vision.mob_templates import TemplateProbe


def test_catalog_preserves_baseline_and_has_independent_evidence():
    review = json.loads(EVIDENCE.read_text(encoding="utf8"))
    assert review["profile"] == "mscw" and review["version"] == 1
    detection = load_detection()
    baseline = detection["template_benchmark"]["folders"]
    promoted = set(review["verified"])
    assert len(promoted) == 8
    assert set(review["keep_strict_threshold"]) == promoted
    assert not promoted.intersection(baseline)
    assert all(review["verified"].values())
    assert sum(not marks for marks in review["frames"].values()) == 3
    for species in promoted:
        clips = {p.rsplit("/", 1)[0] for p, marks in review["frames"].items() if species in marks}
        assert len(clips) >= 2


def test_replay_detects_relaxed_gate_mislocalization_and_control_hits(tmp_path):
    review = {
        "profile": "mscw", "version": 1, "verified": {"example": "fixture"},
        "keep_strict_threshold": ["example"],
        "frames": {"a/1.png": {"example": [[5, 5]]}, "b/1.png": {"example": [[5, 5]]}, "c/1.png": {}},
    }
    for name in review["frames"]:
        path = tmp_path / name
        path.parent.mkdir()
        assert cv2.imwrite(str(path), np.zeros((10, 10, 3), np.uint8))
    good = {"species": "example", "score": 1., "box": [3, 3, 7, 7]}
    probe = SimpleNamespace(poses=[("example",)], settings={"min_fraction": 0.5, "candidate_min_fraction": 0.8})

    def replay(first, second, control):
        results = iter([first, second, control])
        probe.match_poses = lambda frame, poses, floor: (next(results), [])
        return audit(probe, review, tmp_path)

    assert replay([good], [good], [])["passed"]
    assert not replay([good], [], [])["passed"]
    assert not replay([good], [dict(good, score=.7)], [])["passed"]
    assert not replay([good], [dict(good, box=[0, 1, 5, 5])], [])["passed"]
    assert not replay([good], [good], [good])["passed"]
    assert not replay([good, good], [good], [])["passed"]
    (tmp_path / "c/1.png").unlink()
    with pytest.raises(FileNotFoundError):
        replay([good], [good], [])


def test_reviewed_capture_regression():
    review = json.loads(EVIDENCE.read_text(encoding="utf8"))
    explicit = os.environ.get("MSAP_RECORDING_FIXTURES")
    fixtures = Path(explicit) if explicit else ROOT / "tests/fixtures"
    if not explicit and not all((fixtures / p).is_file() for p in review["frames"]):
        pytest.skip("Local MSCW regression recordings unavailable")
    probe = TemplateProbe.for_live(load_detection())
    result = audit(probe, review, fixtures)
    assert result["passed"], result
    assert len(result["unmatched_marks"]) <= 7
