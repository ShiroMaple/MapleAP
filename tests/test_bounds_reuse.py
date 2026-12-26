"""Regression for multiple historical annotations of one continuous platform."""
import json
import os
from unittest.mock import Mock

import pytest

from src.decision import patrol_bounds as pb
from tests.test_patrol_bounds import PROFILE, CHAR_A, _settings, _synthetic_sample
from tools.patrol_setup import PatrolSetup


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    return _settings()


def annotated(lo=15, hi=101, y=86):
    return pb.Bounds(lo, hi, y, 2, lo+5, hi-5, 5)


def sample(x=50, y=86):
    return _synthetic_sample(xy=(x, y))


def save(cfg, bounds, x=50):
    return pb.save_bounds(PROFILE, CHAR_A, sample(x, bounds.y), bounds, cfg, replace_current=True)


def historical_duplicates(cfg):
    latest = save(cfg, annotated())
    for i in range(8):
        old = latest.with_name(f"previous_{i}.json")
        data = json.loads(latest.read_text())
        data["bounds"].update(left=i, right=130, patrol_left=i+5, patrol_right=120)
        data["updated_at"] -= i+1
        old.write_text(json.dumps(data))
        # A copied file's mtime cannot supersede a later human confirmation.
        os.utime(old, (data["updated_at"]+200,)*2)
    return latest


def test_latest_confirmation_survives_duplicates_and_redraw(cfg):
    latest = historical_duplicates(cfg)
    assert pb.load_bounds(PROFILE, CHAR_A, sample(), cfg) == annotated()
    assert pb.load_bounds(PROFILE, CHAR_A, sample(110), cfg) is None
    count = len(list(latest.parent.glob("*.json")))
    for bounds in (annotated(20, 90), annotated(21, 80)):
        assert save(cfg, bounds) == latest
        assert len(list(latest.parent.glob("*.json"))) == count
        assert pb.load_bounds(PROFILE, CHAR_A, sample(), cfg) == bounds
        assert pb.load_bounds(PROFILE, CHAR_A, sample(98), cfg) is None


def test_duplicate_range_does_not_replace_other_platforms(cfg):
    latest = historical_duplicates(cfg)
    separate = annotated(112, 150)
    higher = annotated(25, 112, 74)
    for b,x in [(separate,140),(higher,50)]:
        assert save(cfg, b, x) != latest
    assert save(cfg, annotated(19, 92)) == latest
    assert pb.load_bounds(PROFILE, CHAR_A, sample(140), cfg) == separate
    assert pb.load_bounds(PROFILE, CHAR_A, sample(50,74), cfg) == higher


def test_saved_confirmation_at_slope_top_beats_legacy_single_range(cfg):
    pb.save_bounds(PROFILE, CHAR_A, sample(y=82), pb.Bounds(5,130,82,2), cfg)
    save(cfg, annotated())
    assert pb.load_bounds(PROFILE, CHAR_A, sample(y=82), cfg) == annotated()


def test_launch_reuses_without_editor_unless_requested(cfg, monkeypatch):
    historical_duplicates(cfg)
    setup = PatrolSetup(PROFILE, CHAR_A, cfg)
    setup.reader.read = Mock(return_value=sample())
    edit = Mock(return_value=annotated(20,90))
    monkeypatch.setattr("tools.patrol_bounds_editor.edit_bounds", edit)
    setup.select(None)
    assert setup.bounds == annotated() and not setup.edited
    edit.assert_not_called()
    setup.select(None, redraw=True)
    edit.assert_called_once()
    assert setup.edited and setup.bounds == annotated(20,90)


@pytest.mark.parametrize("rebase", [False, True])
def test_reopen_on_slope_preserves_values_and_live_marker(cfg, rebase):
    from tools.patrol_bounds_editor import PatrolBoundsEditorSession
    from tests.test_patrol_bounds import _http_request
    b = pb.Bounds(10, 120, 86, 1.5, 24, 92, 6.5)
    save(cfg, b)
    with PatrolBoundsEditorSession(PROFILE, CHAR_A, sample(78,82), cfg) as session:
        headers = {"X-Patrol-Token": session.token, "Content-Type": "application/json"}
        status, _, raw = _http_request(session.url, "GET", "/api/state", headers=headers)
        assert status == 200
        payload = json.loads(raw)
        assert payload["player"] == {"x": 78, "y": 82}
        assert payload["initial_bounds"] == vars(b)
        def submit(y):
            return _http_request(session.url, "POST", "/api/save", headers=headers,
                                 body=json.dumps(dict(vars(b), y=y)).encode())[0]
        assert submit(85) == 400
        assert submit(82 if rebase else 86) == 200
        assert session.wait() == pb.Bounds(10,120,82 if rebase else 86,1.5,24,92,6.5)


def test_invalid_revision_cannot_hide_valid_confirmation(cfg):
    path = save(cfg, annotated())
    data = json.loads(path.read_text())
    data["updated_at"] += 1
    data["bounds"]["patrol_right"] = 145
    path.with_name("invalid.json").write_text(json.dumps(data))
    assert pb.load_bounds(PROFILE, CHAR_A, sample(), cfg) == annotated()
