"""Run the real trial factories with simulated capture and no input loop."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.version import __version__ as APP_VERSION

from tools import trial_v111 as runner, trial_v132


@pytest.mark.parametrize("baseline,value", [(True, "same"), (False, "invalid")])
def test_invalid_option_before_capture(trial_cli, baseline, value, monkeypatch):
    run = Mock()
    monkeypatch.setattr(runner, "run", run)
    with pytest.raises(SystemExit) as exc:
        trial_cli("bad", "--floor-strategy", value, baseline=baseline)
    assert exc.value.code == 2
    run.assert_not_called()


@pytest.mark.parametrize("trial_cli", ["0.14", APP_VERSION], indirect=True)
def test_strategy_reaches_policy_record_and_fingerprint(trial_cli, monkeypatch, tmp_path):
    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = object()
    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(window_by_id=lambda _: SimpleNamespace(pid=10),
                                         is_window_focused=None, visible_windows=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0., None, (300, 610)))
    monkeypatch.setattr(trial_v132.PassagePlatform, "warmup_frame", lambda *_: None)
    policies = []
    def record(loop, frames):
        policies.append(getattr(loop.pipeline, "floor_strategy", None))
    monkeypatch.setattr(runner.SceneLoop, "run", record)

    # Both magician and assassin resolve patrol settings, so simulate the map for both.
    import numpy as np
    from src.decision import patrol_bounds as pb
    from tools import patrol_bounds_editor
    sample = pb.MiniSample(np.zeros((150, 160, 3), np.uint8), (54., 91.), np.ones((3, 5)))
    monkeypatch.setattr(pb.MinimapReader, "read", lambda self, frame: sample)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    def edit(profile, character, snapshot, options):
        b = pb.Bounds(30., 120., 91., 2.)
        pb.save_bounds(profile, character, snapshot, b, options, replace_current=True)
        return b
    editor = Mock(side_effect=edit)
    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", editor)

    old = trial_cli("old", baseline=True)
    auto = trial_cli("auto")
    same = trial_cli("same", "--floor-strategy", "same")
    assert old["seconds"] == 120 and auto["seconds"] == same["seconds"] == 180
    assert policies == [None, "auto", "same"]
    assert same["patrol_bounds"]["edited"] and editor.call_count == 1
    assert "floor_strategy" not in old and old["version"] == "0.13.2"
    assert auto["version"] == trial_cli.version and auto["floor_strategy"] == "auto"
    assert same["floor_strategy"] == "same"
    assert (auto["job"], auto["character"], auto["skill"]) == ("magician", "shiftgolf", "Magic Claw")
    assert "job" not in old and "character" not in old
    for key in ("settings_sha256", "base_sha256"):
        assert len({old[key], auto[key], same[key]}) == 3

    # The same map now has a magician mark. The assassin must still create its own.
    editor.reset_mock()
    def check_binding(loop, frames):
        assert loop.pipeline.patrol_bounds.platform_left == 30.
        assert loop.pipeline.patrol_bounds.left == 42.5
        assert loop.pipeline.patrol_bounds.right == 107.5
        assert loop.pipeline.patrol_lease_allowed(None, "left")
    monkeypatch.setattr(runner.SceneLoop, "run", check_binding)
    opts = ("--floor-strategy", "same", "--job", "assassin", "--character", "assassin_main",
            "--attack-key", "jump+a")
    assert trial_cli("first", *opts)["patrol_bounds"]["edited"]
    ordinary = trial_cli("again", *opts)
    assert not ordinary["patrol_bounds"]["edited"] and not ordinary["one_shot"]
    permissions = ("--predict-attacks",) if trial_cli.version == APP_VERSION else ()
    enabled = trial_cli("once", *opts, *permissions, "--one-shot")
    assert enabled["one_shot"] and enabled["settings_sha256"] != ordinary["settings_sha256"]
    assert trial_cli("redraw", *opts, "--edit-bounds")["patrol_bounds"]["edited"]
    assert editor.call_count == 2

    # Paired marks and single-floor marks on the same map must never collide.
    from tools import paired_editor
    pair = dict(upper=dict(left=32., right=78., patrol_left=42., patrol_right=66.,
                           height_tolerance=4., tolerance=2., y=72.),
                lower=dict(left=20., right=110., patrol_left=32., patrol_right=98.,
                           height_tolerance=4., tolerance=2., y=91.), rope_x=36.)
    def edit_pair(frame, sample, plate, options, previous, save):
        assert previous == (None if paired_editor.edit_pair.call_count == 1 else pair)
        save(pair)
        return pair
    monkeypatch.setattr(paired_editor, "edit_pair", Mock(side_effect=edit_pair))
    def check_pair(loop, frames):
        assert loop.pipeline.paired.name == "lower"
        assert loop.pipeline.patrol_bounds.left == 32.
        assert loop.pipeline.route is None
    monkeypatch.setattr(runner.SceneLoop, "run", check_pair)
    args = ("--floor-strategy", "paired", *opts[2:])
    assert trial_cli("pair", *args)["patrol_bounds"]["edited"]
    assert not trial_cli("pair_again", *args)["patrol_bounds"]["edited"]
    assert trial_cli("pair_redraw", *args, "--edit-bounds")["patrol_bounds"]["edited"]
    assert paired_editor.edit_pair.call_count == 2
    monkeypatch.setattr(runner.SceneLoop, "run", check_binding)
    assert not trial_cli("original", *opts)["patrol_bounds"]["edited"]
