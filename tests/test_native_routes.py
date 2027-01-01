"""Route editors, the map store and the live reader using only offline inputs."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.core.config import config
from src.core.map_survey import MapSurvey
from src.decision.loadout import resolve
from src.decision.patrol_bounds import Bounds
from src.decision.route_map import bind_map
from src.decision.route_marks import RouteMarks
from src.gui.route_editor import RouteEditorDialog
from src.vision.map_observation import MapObserver
from tests.test_map_observation import _widget
from tests.test_route_map import cn
from tools.native_routes import SinglePlan
from tools.paired_setup import PairedSetup
from tools.patrol_setup import PatrolSetup, route_settings
from tools.route_channel import bind_channel


class OfflineEditor:
    def __init__(self):
        self.models = []
        self.saved = []

    def check_active(self):
        return None

    def edit_route(self, model, submit, *, cancelled, timeout):
        self.models.append(model)
        assert model["map_source"] == "library" and timeout > 0
        assert model["viewport"][:2] == [0, 0]
        assert not cancelled or not cancelled()
        d = RouteEditorDialog(None, model)
        d.show()
        try:
            x, y = model["player"]["x"], model["player"]["y"]
            assert not d.save.isEnabled()
            if d.paired:
                d.draw_interval("outer", x-40, x+40, y-30)
                d.draw_interval("outer", x-48, x+36, y)
                d.change("rope_x", x-3)
            else:
                d.draw_interval("outer", x-44, x+40, y)
            assert d.save.isEnabled(), d.message.text()
            packets = []
            d.submitted.connect(packets.append)
            d.save.click()
            assert len(packets) == 1 and d.busy and d.isVisible()
            result = submit(packets[0])
            d.saved()
            assert not d.isVisible()
            self.saved.append(result)
            return result
        finally:
            d.hide()
            d.deleteLater()


@pytest.mark.parametrize("mode", ["same", "paired"])
def test_real_dialog_to_library_and_start_without_browser(tmp_path, qapp, monkeypatch, mode):
    from tests.test_bounded_patrol import _make_pipe
    from tools import paired_editor, patrol_bounds_editor
    from src.decision import patrol_bounds

    monkeypatch.setattr(patrol_bounds_editor.webbrowser, "open", lambda *a, **k: pytest.fail("browser"))
    monkeypatch.setattr(paired_editor, "edit_pair", lambda *a, **k: pytest.fail("legacy"))
    monkeypatch.setattr("src.decision.route_map.get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(patrol_bounds, "get_runtime_root", lambda: tmp_path)
    profile = resolve(config.profile_data("mscw_classic"), "assassin", "assassin_main", attack_key="jump+a")
    opts = route_settings(profile, mode)
    frame = _widget()
    obs = MapObserver(profile).read(frame)
    survey = MapSurvey(profile, root=tmp_path, enabled=True)
    assert survey._collect(obs, 0)["reason"] == "ok"
    survey.set_alias(obs.map_id, "Saved map")
    survey.set_paused(obs.map_id, True)
    editor = OfflineEditor()

    def setup():
        if mode == "same":
            return PatrolSetup("mscw_classic", "test", opts)
        return PairedSetup("mscw_classic", "test", opts, (90., 120.))

    with bind_channel(editor):
        first = setup()
        meta = first.select(frame, redraw=True)
        assert first.edited and meta["route_map"]["map_id"] == obs.map_id
        assert editor.models[0]["alias"] == "Saved map"
        assert first.sample.xy == obs.player
        # With a paused canvas, saved routes remain usable and isolated by character.
        second = setup()
        assert second.select(frame, check_only=True) == meta
        assert not second.edited and len(editor.saved) == 1
        pipe = _make_pipe()
        second.bind(pipe, frame)
        assert pipe.patrol_bounds.assess_minimap(frame).xy == obs.player
        mismatch = pipe.patrol_bounds.assess_minimap(_widget("sunset_sky"))
        assert mismatch.status == "map_mismatch" and not mismatch.allows("right")
        if mode == "same":
            assert first.bounds.left == obs.player[0]-44
        else:
            assert second.start == "lower" and pipe.paired.rope_x == obs.player[0]-3
        survey.rebuild(obs.map_id)
        with pytest.raises(ValueError, match="重建"):
            second.bind(pipe, frame)
        survey.restore(obs.map_id)
        assert setup().select(frame, check_only=True) == meta
    assert not list(tmp_path.rglob("*.json"))


def test_signed_map_growth_and_rebuild_cannot_misplace_or_overwrite_routes(cn, tmp_path):
    profile, reader, observer, frame = cn
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    capture = frame()
    sample = observer.read(capture)
    uid = sample.map_id
    assert service._collect(sample, 0)["reason"] == "ok"

    def marks(mode="same", owner="Alice"):
        binding = bind_map("classic_cn", reader, reader.read(capture), root=tmp_path)
        return RouteMarks(binding, "classic_cn", owner, reader.options, mode)

    initial = marks()
    stale = marks()
    bounds = Bounds(20, 120, 48, 2, 40, 100, 3)
    initial.save(bounds, lambda: None)
    with pytest.raises(ValueError, match="已更新"):
        stale.save(bounds, lambda: None)
    assert marks(owner="Bob").load() is None
    upper, lower = replace(bounds, y=16), bounds
    pair = dict(upper=vars(upper), lower=vars(lower), rope_x=68)
    marks("paired").save(pair, lambda: None)
    assert service._collect(observer.read(frame(-26, -14)), 0)["reason"] == "ok"
    assert marks().load() == Bounds(46, 146, 62, 2, 66, 126, 3)
    route = marks("paired").load()
    assert route["upper"]["y"] == 30 and route["lower"]["y"] == 62 and route["rope_x"] == 94
    initial.check_current()
    service.rebuild(uid)
    with pytest.raises(ValueError, match="重建"):
        initial.save(bounds, lambda: None)
    assert service._collect(sample, service._generation)["reason"] == "ok"
    assert marks().load() is None and marks("paired").load() is None
    service.restore(uid)
    assert marks("paired").load() == route


def test_unreviewed_stale_or_cancelled_single_cannot_save(cn, tmp_path):
    profile, reader, observer, frame = cn
    capture = frame()
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    assert service._collect(observer.read(capture), 0)["reason"] == "ok"
    route = bind_map("classic_cn", reader, reader.read(capture), root=tmp_path)
    marks = RouteMarks(route, "classic_cn", "user", reader.options, "same")
    plan = SinglePlan("classic_cn", "user", route.sample, reader.options, marks, None)
    data = dict(left=20, right=120, y=48, tolerance=2, patrol_left=35, patrol_right=100, height_tolerance=3)
    with pytest.raises(ValueError):
        plan.submit(data)
    data["review"] = dict(id="expired", y=48, left=dict(value=20, source="manual"),
                          right=dict(value=120, source="manual"))
    with pytest.raises(ValueError):
        plan.submit(data)
    data["review"]["id"] = plan.model["review_id"]
    counter = []

    def stop():
        if counter:
            raise RuntimeError("stopped")
        counter.append(True)

    with bind_channel(SimpleNamespace(check_active=stop)), pytest.raises(RuntimeError, match="stopped"):
        plan.submit(data)
    assert route.store.load_route(*marks.key) == (0, None)
