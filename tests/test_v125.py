from queue import SimpleQueue
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.v09 import ROOT
from src.decision.v125 import Cast, LabelPolicy
from src.scene.tracker import Settings
from src.vision.mob_label import MobLabel
from tests import test_v123 as repeat
from tests.test_v124 import BASE, BAR, MOB, PROFILE, Policy, bar, scene
from tools.trial_v125 import LabelExecutor


OPTIONS = yaml.safe_load((BASE/"mscw_classic/v125.yaml").read_text())
ROOT_LABELS = ROOT/"assets/templates/profiles/mscw_classic/mob_labels"


@pytest.fixture
def policy():
    labels = {s: MobLabel(ROOT_LABELS/v["template"], v) for s, v in OPTIONS["labels"].items()}
    tracker = Settings(**PROFILE["vision"]["detection"]["scene"])
    result = LabelPolicy(Policy(.45, 3, .24, .25, 300, 64, 42), tracker, 22, BAR, SimpleQueue(),
                         labels=labels, similarity=OPTIONS["similarity"])
    result.image = np.zeros((400, 1200, 3), np.uint8)
    return result


def draw(policy, species=MOB, x=800):
    cfg = OPTIONS["labels"][species]
    stamp = cv2.imread(str(ROOT_LABELS/cfg["template"]))
    h, w = stamp.shape[:2]
    left, top = x + cfg["offset"][0], 300 + cfg["offset"][1]
    policy.image[top:top+h, left:left+w] = stamp


@pytest.mark.parametrize("species", [MOB, "stump"])
def test_real_label_and_lower_hp_during_occlusion(policy, species):
    draw(policy, species)
    bar(policy.image)
    policy.strikes.put(Cast(species, 800, 300, 1., "right", .9))
    row = policy.step(scene(1, 1.8, 280), "external")
    assert row["eligible"] and row["label_species"] == species
    assert row["action"] == "wait" and row["side"] == "right"
    assert row["target_dx"] == 200 and row["focus_evidence"] == "label"


@pytest.mark.parametrize("case", ["no_cast", "no_name", "wrong_name", "no_bar", "same_hp",
                                  "wrong_side", "out_of_range", "lost_view"])
def test_never_follow_from_stale_or_unrelated_ui(policy, case):
    x = 930 if case == "out_of_range" else 800
    if case != "no_name":
        draw(policy, "stump" if case == "wrong_name" else MOB, x)
    if case != "no_bar":
        bar(policy.image, x)
    if case != "no_cast":
        policy.strikes.put(Cast(MOB, x, 300, 1., "left" if case == "wrong_side" else "right",
                                .5 if case == "same_hp" else 1.))
    frame = scene(1, 1.8)
    if case == "lost_view":
        frame["view"] = "uncertain"
    assert not policy.step(frame, "external")["eligible"]


def test_first_strike_measures_existing_health(policy):
    bar(policy.image)
    assert policy.step(scene(1, 1., 800), "external")["bar_fraction"] == .5


def test_repeat_gate_feedback_and_no_double_tap(policy, monkeypatch):
    monkeypatch.setattr(repeat, "RepeatExecutor",
                        lambda *args, **kw: LabelExecutor(*args, strikes=policy.strikes, **kw))
    executor, now = repeat.runner()
    executor.ready = 1.85
    draw(policy)
    bar(policy.image)
    policy.strikes.put(Cast(MOB, 800, 300, 1., "right", 1.))
    sent = []
    for n, at in enumerate((1.78, 1.81, 1.88, 1.95), 1):
        f = scene(n, at)
        row = policy.step(f, "external")
        now[0] = at
        row.update(time=at, target_species=row.get("label_species"), facing="right",
                   world_x=600, world_feet=300, platform=f["reference"])
        executor.publish(row, Mock())
        sent.append(executor.apply(row, at, 90))
    assert sent == ["idle", "idle", "attack", "idle"]
    assert policy.focus.before == .5 and not row["eligible"]
    assert executor.keys.key_down.call_count == executor.keys.key_up.call_count == 1


@pytest.mark.parametrize("side", ["left", "right"])
def test_leaning_cast_requires_same_side_and_current_target(monkeypatch, side):
    from src.decision.v09 import Pose, settings
    from tools.trial_v124 import FocusPlatform
    from tools.trial_v125 import LabelPlatform

    cfg = settings(PROFILE)
    standing = Pose(cfg)
    platform = object.__new__(LabelPlatform)
    platform.route = Mock()
    platform.cast_pose = Pose(dict(cfg, pose=dict(cfg["pose"], region=OPTIONS["cast_region"])))
    frame = np.zeros((200, 300, 3), np.uint8)
    template = standing.samples[side]
    h, w = template.shape
    left = 150 + (36 if side == "right" else -36) - w//2
    frame[80:80+h, left:left+w] = template[:, :, None]
    row = dict(position=(150, 150), facing=None, eligible=True, side=side,
               phase="combat", focus_evidence="label")
    monkeypatch.setattr(FocusPlatform, "step", lambda *args: row.copy())
    assert standing.read(frame, row["position"]) is None
    assert platform.step(frame, 1.)["facing"] == side
    row["focus_evidence"] = "memory"
    assert platform.step(frame, 1.)["facing"] is None
    row.update(focus_evidence="visible", side="left" if side == "right" else "right")
    assert platform.step(frame, 1.)["facing"] is None


def test_skill_spacing_across_species_and_skipped_turn(monkeypatch):
    monkeypatch.setattr(repeat, "RepeatExecutor",
                        lambda *args, **kw: LabelExecutor(*args, strikes=SimpleQueue(), **kw))
    executor, now = repeat.runner()
    executor.turn_done = .05
    assert repeat.submit(executor, now, .1, action="attack", target_species="other") == "aligned"
    assert executor.turn_done == .05
    assert repeat.submit(executor, now, .15, target_species="other") == "attack"
    assert executor.ready == pytest.approx(1.)
    assert repeat.submit(executor, now, .94) == "idle"
    assert repeat.submit(executor, now, .99) == "idle"
    assert repeat.submit(executor, now, 1., world_x=500, target_dx=-100, world_feet=300) == "attack"
    assert executor.processing["cast_gap_ms"] == 850


@pytest.mark.parametrize("rope_x, expected", [(None, "pause"), (320, "pause"), (200, "up")])
def test_overlap_at_rope_start_needs_aligned_rope(rope_x, expected):
    from src.decision.v09 import settings
    from src.decision.v10 import v10_settings
    from src.decision.rope_trip import Rope
    from tools.trial_v125 import RopeStart

    trip = RopeStart(dict(settings(PROFILE), labels=OPTIONS), v10_settings(PROFILE), 0, 120)
    pipe = Mock(stop_reason=None)
    pipe.scene.offset = (0, 0)
    pipe.scene.pending_since = None
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.support.span.return_value = (0, 600)
    pipe.search.options = dict(floor_slop_px=20)
    trip.vision.find = Mock(return_value=[] if rope_x is None else [Rope(rope_x, 100, None)])
    frame = np.zeros((400, 600, 3), np.uint8)
    patch = trip.upper.samples["back"]
    h, w = patch.shape
    frame[146:146+h, 181:181+w] = patch[:, :, None]
    row = dict(position=(200, 220), facing=None, platform=None)
    trip.step(pipe, row, frame, .1)
    assert row["action"] == expected
    assert bool(row.get("partial_back")) == (expected == "up")
