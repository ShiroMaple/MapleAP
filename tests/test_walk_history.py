from src.scene.walk_history import WalkHistory
from tests.test_trial_buffs import make_actor, tick
from tests.test_patrol_recovery import target


def test_only_connected_footprints_survive():
    h = WalkHistory()
    c = dict(max_age_sec=.3, max_stride_px=26, max_rise_px=5, level_band_px=22)
    for i in range(10):
        assert h.observe(i/10, 100+i*10, 100+i, (90, 210), c) == (100, 100+i*10)
    assert h.observe(1, 185, 109, (180, 210), c) == (100, 190)
    assert h.observe(1.1, 175, 109, (150, 180), c) == (175, 175)
    assert h.observe(1.2, 180, 140, (150, 210), c) == (180, 180)
    assert h.observe(1.8, 190, 140, (150, 210), c) == (190, 190)
    assert h.observe(1.9, 250, 140, (150, 300), c) == (250, 250)


def test_probe_needs_clearance_and_rechecks_ground():
    ex, keys = make_actor("ctrl")
    view = target(85, side=None, step_side="right", action="pause", reason="narrow_support",
                  eligible=False, combat_lock=False)
    assert tick(ex, 0, **view) == "buff_haste"
    assert tick(ex, 1, **view) == "buff_booster"
    assert tick(ex, 2, **view) == "idle"
    assert tick(ex, 2.1, **view, probe_room=85) == "right"
    ex.cancel.wait.assert_called_with(ex.walk["probe_sec"])
    assert ex.held is None
    assert tick(ex, 2.2, **view, probe_room=85) == "idle"
    view["platform"]["right"] = 670
    assert tick(ex, 3, **view, probe_room=85) == "idle"


def test_two_views_clip_old_wide_span_and_follow_camera():
    from tests.test_v14 import make_pipe
    import numpy as np
    pipe = make_pipe("same")
    pipe.route.home = 150
    pipe.scene.camera.metrics = {"view": "stable"}
    s = pipe.scene.support
    s.bounds.append((10, 700))
    image = np.zeros((300, 800, 3), dtype=np.uint8)

    def observe(at, shift, trace):
        pipe.scene.offset = shift, 0
        s.trace = trace
        view = dict(platform=dict(left=10, right=700, x=300+shift, feet=150),
                    position=(300+shift, 160))
        pipe.route._follow_grade(pipe, view, image, at)
        return view

    assert "rock_confirmed" not in observe(1, 0, (60, 570))
    view = observe(1.1, 10, (40, 510))
    assert view["rock_confirmed"] == (70, 510)
    assert view["platform"]["right"] == 510
    assert view["flat_span"] == (10, 700)
    assert "rock_confirmed" not in observe(2, 0, (60, 570))
    s.history.last = (1, 300, 150, 100, 300, 150)
    s.update(image, dict(screen=None, state="lost"), (0, 0))
    assert s.history.last is None
    assert not hasattr(make_pipe("auto").scene.support, "trace")
