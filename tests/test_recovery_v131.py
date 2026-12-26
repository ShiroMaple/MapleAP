from types import SimpleNamespace

import pytest
import yaml

from src.decision.v09 import ROOT
from src.decision.v112 import RecoveringScene, settings, LostTranslation
from src.scene.dynamic import DynamicScene, Seed
from src.scene.motion import MotionSettings


@pytest.mark.parametrize("visible", [True, False])
def test_recovered_camera_can_wait_for_landing_only_with_player(monkeypatch, visible):
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    s = profile["vision"]["detection"]
    original = SimpleNamespace(cfg=MotionSettings(**s["motion"]), tracker=None,
                               density=None, glyph_min=200, seed=Seed((1,1),auto_floor=True))
    scene = RecoveringScene(original, s["sample_studio"], dict(settings(profile), landing_recovery_sec=1.0))

    def step(self, image, frame):
        self.camera.metrics = dict(view="shift")
        if image is None:
            raise LostTranslation()
        return dict(registered=True, player=dict(state="still", screen=(1,1) if visible else None),
                    reference={"x": 1} if image else None)

    monkeypatch.setattr(DynamicScene, "step", step)
    def tick(t, image):
        return scene.step(image, dict(captured=t, streams={"external": {}}))
    assert tick(0, None)["reference"] is None
    assert tick(.4, False)["reference"] is None
    if not visible:
        assert not tick(.51, False)["registered"]
        return
    assert tick(.51, True)["reference"] is None
    assert tick(.59, True)["reference"]
    tick(1, None)
    tick(1.3, False)
    tick(1.7, False)
    assert not tick(2, False)["registered"]
