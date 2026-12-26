from types import SimpleNamespace

import pytest
import yaml

from benchmarks.mobs.v111.measure import measure
from src.decision.v09 import ROOT, command, settings
from src.decision.v111 import Explore, settings as options


@pytest.fixture
def search():
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    policy = SimpleNamespace(margin=64, reach=135, step_px=42)
    return Explore(settings(profile), profile, policy, options(profile))


def step(s, at, x, left=0, right=1800, dx=0, targets=(), feet=300, reason="empty"):
    r = command("wait", reason)
    r["platform"] = dict(x=x+dx, left=left+dx, right=right+dx, feet=feet)
    s.step(r, at, (dx, 0), lambda ref: targets)
    return r


def test_scroll_and_reacquire(search):
    for i in range(121):
        x = 1600 - max(0, i-20)*11
        dx = max(0, 900-x)
        r = step(search, i/10, x, dx=dx)
        if i>=20:
            assert r["action"] == "left"
    assert r["explored"] == [500,1600]
    for t in (12.5,13):
        r = step(search, t, 500, dx=400, targets=[1200])
    assert r["reason"] == "distant" and r["action"] == "right"
    assert not r["eligible"]


def test_do_not_double_back_after_brief_loss(search):
    step(search, 0, 1600)
    assert step(search, 2, 1600)["action"] == "left"
    search.reset()
    step(search, 3, 600)
    assert step(search, 5, 600)["action"] == "left"


def test_edge_and_revisit(search):
    step(search, 0, 1500)
    step(search, 2, 1500)
    for t in (3, 3.1, 3.2):
        r = step(search, t, 110)
        assert r["action"] == "pause"
    assert r["edge_reached"] == "left"
    assert step(search, 3.3, 110)["action"] == "right"
    for t in (4, 4.1, 4.2):
        r = step(search, t, 1690)
    assert r["edge_reached"] == "right"
    assert step(search, 5, 1690)["reason"] == "covered"
    assert step(search, 5+search.options["revisit_sec"], 1690)["action"] == "left"


def test_transient_edge_and_stall(search):
    step(search, 0, 1500)
    step(search, 2, 1500)
    assert step(search, 2.2, 1500, left=1450)["action"] == "pause"
    assert step(search, 2.3, 1500)["action"] == "left"
    assert step(search, 5, 1500)["reason"] == "exploration_stalled"


def test_new_floor_halts(search):
    step(search, 0, 888)
    assert step(search, 1, 888, feet=600)["reason"] == "platform_changed"


def test_two_sided_narrow_platform(search):
    for i in range(50):
        assert step(search, i/10, 100, right=200)["action"] in ("pause", "wait")


def test_coverage_and_censoring():
    rows = [dict(frame=i, platform=dict(x=100,left=0,right=200), world_x=x, time=i,
                 reason="approach" if i==4 else "empty", scan_x=[])
            for i,x in enumerate([100,200,100,200,100,200,100,200,100])]
    d = dict(rows=rows, start=0, gap_sec=1, scene="A", version="0.11.1", settings_sha256="a",
             stats=dict(stop="deadline", mode="execute"))
    result = measure(d, 2)
    assert result["scan_union_px"] == 300 and result["camera_span_px"] == 100
    first, last = result["searches"]
    assert first["found_sec"] == 4 and last["found_sec"] is None and last["observed_sec"] == 3


def test_truncated_span_does_not_mark_both_ends(search):
    step(search, 0, 1700)
    for i in range(5):
        r = step(search, 2+i/10, 1700, left=1600)
        assert r["reason"] == "narrow_support"
    assert step(search, 3, 1700)["action"] == "left"
    assert not search.visited


def test_read_only_does_not_expect_actual_movement(search):
    search.executing = False
    for i in range(30):
        r = step(search, i, 1700)
    assert r["action"] == "left" and not search.fault


def test_closed_loop_hidden_and_empty():
    from benchmarks.mobs.v111.simulate import simulate
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    old = simulate(profile, "0.11", True)
    new = simulate(profile, "0.11.1", True)
    assert old["searches"][0]["found_sec"] is None
    assert new["searches"][0]["found_sec"] > 0
    assert new["scan_union_px"] > old["scan_union_px"]
    empty = simulate(profile, "0.11.1", False)
    assert empty["searches"][0]["found_sec"] is None
    assert [e["side"] for e in empty["turns"][:2]] == ["left", "right"]
    assert all(e["reverse_px"] > 0 for e in empty["turns"][:-1])


def test_long_blind_interval_does_not_count_as_reacquisition():
    rows = [dict(frame=i, platform=dict(x=100,left=0,right=200) if i not in (4,5) else None,
                 world_x=100, time=i, reason="direct" if i==6 else "empty", scan_x=[])
            for i in range(7)]
    result = measure(dict(rows=rows, start=0, gap_sec=1, scene="A", version="0.11.1",
                          settings_sha256="test", stats=dict(stop="deadline", mode="execute")), 2)
    assert result["searches"][0]["end"] == "lost_platform"
    assert result["searches"][0]["found_sec"] is None


def test_seed_tracks_first_actual_frame(monkeypatch):
    from tools import trial_v111
    from src.scene.dynamic import Seed
    scene = SimpleNamespace(last=None, seed=Seed((10, 10), auto_floor=True))
    rt = SimpleNamespace(scene=scene)
    monkeypatch.setattr(trial_v111, "locate", lambda image, profile: (44, 10))
    trial_v111.seed_first_frame(rt, None, {})
    assert rt.center == scene.seed.plate == (44, 10) and scene.seed.auto_floor
    scene.last = 1
    with pytest.raises(RuntimeError):
        trial_v111.seed_first_frame(rt, None, {})


def test_brake_before_nameplate_occlusion(search):
    step(search, 0, 300, right=1000)
    assert step(search, 2, 300, right=1000)["action"] == "right"
    reserve = search.scan.policy.margin + search.options["edge_lead_px"]
    assert step(search, 3, 1000-reserve, right=1000)["action"] == "pause"
    assert reserve > 3 * search.scan.policy.step_px + search.scan.policy.margin / 2


def test_final_only_defers_write_and_keeps_last_valid_frame(tmp_path):
    import cv2
    import numpy as np
    from tools.trial_v111 import TrialImages
    images = TrialImages(tmp_path, True)
    assert images.finish() is None
    for i in (1, 2):
        frame = np.full((8, 8, 3), i*50, dtype=np.uint8)
        images.capture(i, frame)
        images.record(i, frame)
    images.capture(3, None)
    assert not list(tmp_path.iterdir())
    assert images.finish() == 2
    assert [f.name for f in tmp_path.iterdir()] == ["final.jpg"]
    assert cv2.imread(str(tmp_path/"final.jpg")).mean() == 100


def test_default_retains_full_recording(tmp_path):
    import numpy as np
    from tools.trial_v111 import TrialImages
    images = TrialImages(tmp_path, False)
    for i in (1, 2):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        images.capture(i, frame)
        images.record(i, frame)
    assert images.finish() is None
    assert sorted(f.name for f in tmp_path.iterdir()) == ["1.jpg", "2.jpg"]


def test_startup_waits_for_mac_events_before_capture():
    from unittest.mock import Mock
    from tools.trial_v111 import initial_capture
    cap = Mock(hwnd=1)
    cap.focus_window.return_value = False
    pump = Mock()
    guard = Mock(side_effect=["focus", "focus", None, None])
    assert initial_capture(cap, 1, guard, True, 1, pump) is cap.grab_frame.return_value
    cap.focus_window.assert_called_once_with(1)
    pump.assert_called_once()
    cap.grab_frame.assert_called_once()


@pytest.mark.parametrize("reason", ["hotkey", "interlock"])
def test_startup_never_retries_safety_stop(reason):
    from unittest.mock import Mock
    from tools.trial_v111 import initial_capture
    cap = Mock()
    with pytest.raises(RuntimeError, match=reason):
        initial_capture(cap, 1, Mock(side_effect=["focus", reason]), True, 1)
    cap.grab_frame.assert_not_called()


def test_startup_timeout_no_capture():
    from unittest.mock import Mock
    from tools.trial_v111 import initial_capture
    cap = Mock()
    with pytest.raises(RuntimeError, match="未置前"):
        initial_capture(cap, 1, lambda: "focus", True, 1, Mock(), Mock(side_effect=[0, 2]))
    cap.grab_frame.assert_not_called()


def test_focus_lost_after_capture_does_not_reactivate():
    from unittest.mock import Mock
    from tools.trial_v111 import initial_capture
    cap = Mock(hwnd=1)
    with pytest.raises(RuntimeError, match="focus"):
        initial_capture(cap, 1, Mock(side_effect=[None, "focus"]), True, 1)
    cap.focus_window.assert_not_called()


def test_read_only_does_not_activate_window():
    from unittest.mock import Mock
    from tools.trial_v111 import initial_capture
    cap = Mock(hwnd=1)
    initial_capture(cap, 1, lambda: None, False, 1)
    cap.focus_window.assert_not_called()


@pytest.mark.parametrize("stamp,expected_at", [(9.0, 10.), (10.02, 10.02), (11., 10.), (None, 10.)])
def test_frame_age_includes_screenshot_wait_but_not_window_lookup(stamp, expected_at):
    from tools.trial_v111 import timed_capture
    image = object()
    cap = SimpleNamespace(grab_frame=lambda: image, request_started_at=stamp)
    assert timed_capture(cap, iter([10., 10.08]).__next__) == (expected_at, image)


def test_combo_summary_uses_key_events_and_excludes_navigation():
    from tools.trial_v111 import combo_counts
    rows = [dict(reason="ledge_hop_up", sent="right"), dict(throw_mode="high", sent="idle"),
            dict(jump_press_time=0., attack_press_time=.025),
            dict(jump_press_time=1., throw_mode="high", combo_cancel_reason="focus"),
            dict(jump_press_time=2., throw_mode="high", attack_press_time=2.325)]
    assert combo_counts(rows) == dict(normal_jump=1, normal_attack=1, high_jump=2,
                                      high_attack=1, cancel_focus=1)
