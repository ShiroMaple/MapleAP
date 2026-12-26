from unittest.mock import Mock

import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.v09 import ROOT
from tests.test_approach_feedback import _base_row, _canvas
from tools import trial_v14


@pytest.fixture
def pair():
    base = yaml.safe_load((ROOT/'config/profiles/mscw.yaml').read_text())
    profile = resolve(base, 'assassin', 'assassin_main', attack_key='jump+a', execute=True)
    platform, executor, _ = trial_v14.variant()
    pipe = platform(profile, (500, 610), Mock(waiting=False), executing=False,
                    floor_strategy='same', include_candidates=True)
    pipe.direct = []
    review = pipe.occlusion_review
    assert review
    review.probe = Mock()
    review.probe.match_occluded.return_value = [
        dict(species='fire_boar', raw_score=.98, box=[820, 548, 900, 602])]
    keys = Mock()
    ex = executor(keys, profile['keybindings'], dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003), pipe.policy.cfg, lambda: None, 300., 25.,
                  clock=lambda: 1.17, cfg=pipe.cfg, supply_keys=pipe.v10_cfg['keybindings'],
                  supply_guard=Mock(), supply_pulse=.001)
    ex.cancel.wait = Mock()
    return pipe, ex, keys


def observe(pipe, at, **kwargs):
    row = _base_row(x=500, right=1100, action='right', reason='explore', time=at, **kwargs)
    pipe._step_local_battle(_canvas(), row, at, lambda: at+.01)
    return row


def test_confirmed_shot_stationary_and_receipted(pair):
    pipe, ex, keys = pair
    first = observe(pipe, 1.)
    assert first['action'] == 'right'
    second = observe(pipe, 1.1)
    assert second['action'] == 'attack' and second['stationary']
    assert second['inference']['evidence'] == 'occluded'
    ex.publish(second, Mock())
    assert ex.apply(second, 1.1, 90.) == 'attack'
    keys.key_down.assert_called_once_with(ex.bindings['attack'])
    assert observe(pipe, 1.2)['action'] != 'attack'
    assert pipe.occlusion_review.consumed


def test_review_rejects_priority_and_invalid_frames(pair):
    pipe, _, _ = pair
    for k in ('hungry', 'head_only', 'supply', 'travel', 'camera_rebuilding'):
        assert observe(pipe, 1., **{k: True})['action'] != 'attack'
    pipe.occlusion_review.probe.match_occluded.assert_not_called()
    observe(pipe, 1.1)
    assert observe(pipe, 1.5)['action'] != 'attack'
    r = _base_row(x=500, right=1100, time=1.6, inference={})
    pipe.occlusion_review.step(r, _canvas(), 1.6, (0,0), lambda: 2.)
    assert 'occlusion_review' not in r
    for box in ([890,548,970,602], [340,548,410,602], [840,609,910,665]):
        pipe.occlusion_review.probe.match_occluded.return_value[0]['box'] = box
        for at in (2., 2.1):
            assert observe(pipe, at)['action'] != 'attack'


def test_optional_review_reserves_travel_budget(pair):
    pipe, _, _ = pair
    row = _base_row(x=615, right=700, action='right', reason='explore', time=1.)
    pipe._step_local_battle(_canvas(), row, 1., lambda: 1.16)
    assert row['occlusion_review'] == dict(reject='travel_budget', reserve_ms=100.)
    pipe.occlusion_review.probe.match_occluded.assert_not_called()
