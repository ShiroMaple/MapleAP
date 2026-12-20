from unittest.mock import Mock

import pytest
import yaml

from src.decision.cast_timing import mp_drops, play, report, schedule
from src.decision.v09 import ROOT

CFG = yaml.safe_load((ROOT/"config/profiles/mscw_classic/cast_timing.yaml").read_text())


def frames(mps):
    return [dict(time=i*.05, mp=value, frame=i+1) for i, value in enumerate(mps)]


def test_mp_animation_and_missing_samples():
    rows = frames([98.1, 97.2, 97.2, 96.3, 95.3] + [95.3]*10 + [94.4, 93.5, None, 92.5, 91.6])
    events = mp_drops(rows, **CFG['mp'])
    assert [(e['frame'], e['drop']) for e in events] == [(2, 2.8), (16, 1.8)]
    assert mp_drops(frames([98, 97, 98, 97]), **CFG['mp']) == []
    missing = frames([98, 97, 96])
    missing[-1]["time"] += 1
    assert mp_drops(missing, **CFG["mp"]) == []


def test_play_measures_actual_intervals_without_accumulating_drift():
    now = [0.]
    def wait(t):
        now[0] = max(now[0], t)+.003
        return True
    keys, blocks = Mock(), []
    play(schedule(CFG, .055), CFG["rest_sec"], keys, 'test', blocks, lambda: now[0], wait)
    assert keys.key_down.call_count == keys.key_up.call_count == 28
    assert len(blocks) == 10 and all(b["complete"] for b in blocks)
    assert now[0] < 30
    for b in blocks:
        for p, q in zip(b["presses"], b["presses"][1:]):
            assert q["down"]-p["down"] == pytest.approx(b["requested"]+.003)


def test_emergency_release_and_no_next_key():
    keys, blocks = Mock(), []
    play(schedule(CFG, .055), CFG["rest_sec"], keys, 'test', blocks,
         lambda: 0., lambda t: t < .1)
    keys.key_down.assert_called_once_with("test")
    keys.key_up.assert_called_once_with("test")
    assert len(blocks) == 1 and not blocks[0]["complete"]


def test_long_hold_can_have_multiple_casts_and_pair_can_have_one():
    rows = frames([100]*3 + [98]*14 + [96]*25 + [94]*8)
    blocks = [dict(kind='hold', requested=0, presses=[dict(down=.05, up=1.4)],
                   end=1.8, complete=True),
              dict(kind='pair', requested=.75, presses=[dict(down=2., up=2.05),
                   dict(down=2.75, up=2.80)], end=4., complete=True)]
    result = report(rows, blocks, CFG)
    assert result["groups"][0]["response_gaps"] == [.7]
    assert result["groups"][1]["drops"] == 1


def test_invalid_schedule():
    with pytest.raises(ValueError):
        schedule(dict(CFG, pairs_sec=[0.]), .055)
