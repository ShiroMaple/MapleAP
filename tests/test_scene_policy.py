from copy import deepcopy
import json
from pathlib import Path
from hashlib import sha256

import pytest
import yaml

from src.decision.scene_policy import Policy, ScenePolicy, simulate
from tools.replay_decision import replay

PROFILE = Path(__file__).resolve().parents[1]/"benchmarks/mobs/v06/profile.yaml"


def point(dx, **kw):
    return dict(dict(x=500+dx, observed=True, confirmed=True, height_ok=True), **kw)


def row(i, *points, vx=0, state="moving"):
    return dict(captured=i/20, seq=i, registered=True, view="stable",
                reference=dict(x=500, left=100, right=900),
                player=dict(state=state, screen=[500, 300], velocity=[vx, 0]),
                streams={"external": dict(density=dict(platform={}, projections=list(points)))})


@pytest.fixture
def engine():
    return ScenePolicy(Policy(.45, 3, .24, .25, 135, 64, 42))


@pytest.mark.parametrize("p", [point(40, observed=False), point(45, confirmed=False),
                                point(40, height_ok=False), point(0), point(134), point(500)])
def test_no_strike_without_current_evidence(engine, p):
    for i in range(12):
        assert engine.step(row(i, p), "external")["action"] == "wait"


def test_cooldown_outlives_pause_and_loss(engine):
    assert engine.step(row(0, point(-42)), "external")["side"] == "left"
    for i, state in enumerate(("abrupt", "lost", "acquired"), 1):
        assert engine.step(row(i, point(42), state=state), "external")["action"] == "pause"
    assert engine.step(row(4, point(42)), "external")["reason"] == "cooldown"
    for i in range(5, 9):
        engine.step(row(i), "external")
    assert engine.step(row(9, point(42)), "external")["action"] == "attack"


@pytest.mark.parametrize("sign,side", [(1, "right"), (-1, "left")])
def test_group_direction_and_turn_confirmation(engine, sign, side):
    for i in range(2):
        decision = engine.step(row(i, point(-150*sign), point(175*sign), point(200*sign)), "external")
        assert decision["action"] == ("wait" if i == 0 else side)
    assert engine.step(row(2, point(-195*sign)), "external")["action"] == "wait"
    assert engine.step(row(3, point(-99*sign)), "external")["action"] == "attack"


def test_memory_does_not_extend_grace_or_authorize_hits(engine):
    engine.step(row(0, point(80)), "external")
    for i in range(1, 7):
        decision = engine.step(row(i, point(80, observed=False, confirmed=False), point(-180)), "external")
        assert decision["action"] == ("wait" if i < 6 else "left")


def test_gap_and_invalid_footing(engine):
    for i, key in enumerate(("registered", "reference")):
        frame = row(i, point(60))
        frame[key] = None
        assert engine.step(frame, "external")["action"] == "pause"
    assert engine.step(row(4, point(30)), "external")["reason"] == "gap"
    with pytest.raises(ValueError):
        engine.step(row(4, point(30)), "external")


def test_offline_replay_preserves_source_and_prefix(tmp_path):
    frames = [row(i, point(80)) for i in range(14)]
    profile = yaml.safe_load(PROFILE.read_text())
    meta = json.dumps(dict(profile=profile["profile_name"], frames=frames)).encode()
    (tmp_path/"sequence.json").write_bytes(meta)
    report = dict(version="0.6", profile=profile["profile_name"], sequence_sha256=sha256(meta).hexdigest(),
                  density_settings=dict(reach=135, up=90, down=55, feet_offset=34, floor_tolerance=22),
                  frames=frames)
    source = tmp_path/"scene-v06.json"
    original = json.dumps(report).encode()
    source.write_bytes(original)
    rows = replay(tmp_path, PROFILE)["streams"]["external"]
    assert rows[:6] == simulate(dict(report, frames=deepcopy(frames[:6])), profile, "external")
    assert source.read_bytes() == original
    assert [r["frame"] for r in rows if r["action"] == "attack"] == [1, 10]
    (tmp_path/"sequence.json").write_bytes(meta+b" ")
    with pytest.raises(ValueError, match="mismatch"):
        replay(tmp_path, PROFILE)


@pytest.mark.parametrize("sign", [-1, 1])
def test_receding_detection_does_not_trigger_instant_reversal(engine, sign):
    for i in range(2):
        engine.step(row(i, point(155*sign), point(-255*sign)), "external")
    for i in range(2, 6):
        result = engine.step(row(i, point(385*sign), point(-255*sign)), "external")
        assert result["action"] == "wait"
    assert engine.step(row(6, point(-255*sign)), "external")["action"] == "wait"
    assert engine.step(row(7, point(-255*sign)), "external")["action"] == ("left" if sign > 0 else "right")
    assert engine.step(row(8, point(60*sign)), "external")["action"] == "attack"


def test_offline_gap_recovery_waits_for_original_plate(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from src.capture.scene_sequence import Recorder
    from src.core.config import config
    from src.scene.dynamic import Seed, replay as trace

    monkeypatch.setattr(config, "user_path", str(tmp_path/"unused.yaml"))
    monkeypatch.setattr(config, "_config", {})
    profile = yaml.safe_load(PROFILE.read_text())
    assert config.switch_profile(profile["profile_name"], persist=False)
    size = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    rec = Recorder(tmp_path, profile["profile_name"], size)
    bg = np.random.default_rng(23).integers(0, 150, (size[1], size[0], 3), dtype=np.uint8)
    x, y = size[0]//2, size[1]//2
    for i in range(7):
        image = bg.copy()
        if i != 2:
            cv2.putText(image, "A231", (x-18, y+4), 0, .45, (255, 255, 255), 1)
        rec.offer(image, i+1, rec.started+i*.05+(1 if i >= 2 else 0), 1)
    seq = rec.finish()
    trace(seq, Seed((x, y), auto_floor=True))
    source = seq.path/"scene-v06.json"
    old = source.read_bytes()
    result = replay(seq.path, PROFILE, recover_gaps=True)
    assert result["restart_frames"] == [4]
    assert result["streams"]["v0.3"][2]["action"] == "pause"
    assert result["streams"]["v0.3"][3]["action"] == "pause"
    assert source.read_bytes() == old and not (seq.path/"decision-v07.json").exists()
