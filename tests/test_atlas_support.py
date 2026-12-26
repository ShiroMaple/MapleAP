"""Map mode never authorises a step from an extrapolated or conflicting anchor."""
from unittest.mock import Mock

import cv2
import pytest

from src.decision.v09 import ROOT
from src.scene.platform_atlas import PlatformAtlas
from tests.test_approach_feedback import _make_pair, _base_row, _canvas, RECORD_232229


def mapped():
    pipe, _, _ = _make_pair()
    atlas = PlatformAtlas.load(
        ROOT / 'assets/templates/profiles/mscw_classic/maps/burnt-land-v.draft.json',
        'mscw_classic', (1366, 796))
    pipe.use_atlas(atlas)
    assert pipe.policy.support is pipe.scene.support
    pipe.route.home = 606
    return pipe, pipe.scene.support


def settle(s, image, x, feet, dx=0):
    for _ in range(s.cfg.settle_frames):
        ref = s.update(image, dict(screen=(x, feet+s.cfg.plate_offset), state='stable'), (dx, 0))
    return ref


@pytest.mark.parametrize('frame,ox', [(1606, 0), (3481, 377), (703, 549)])
def test_real_scroll(frame, ox):
    if not (RECORD_232229/f'{frame}.jpg').exists():
        pytest.skip('private capture unavailable')
    pipe, s = mapped()
    image = cv2.imread(str(RECORD_232229/f'{frame}.jpg'))
    ref = settle(s, image, 710, 606, -ox)
    assert s.location['status'] == 'ok'
    assert abs(ref.right+ox-1349) <= 1
    assert pipe.visible_floor(image, vars(ref)) is None


def test_anchor_loss_and_conflict():
    pipe, s = mapped()
    img = _canvas()
    s.atlas.locate = Mock(return_value=dict(status='ok', offset=[549, 0]))
    assert settle(s, img, 390, 606)
    s.atlas.locate.return_value = dict(status='lost')
    player = dict(state='stable', screen=(390, 606+s.cfg.plate_offset))
    assert s.update(img, player, (0, 0))
    assert s.location['status'] == 'coast'
    assert not s.candidates(dict(x=720), ['right'], pipe.cfg['ledge_move'], 1366)
    player['screen'] = (790, player['screen'][1])
    assert s.update(img, player, (0, 0)) is None
    s.atlas.locate.return_value = dict(status='ok', offset=[430, 0])
    assert s.update(img, player, (0, 0)) is None
    assert s.location['status'] == 'conflict'
    s.atlas.locate.return_value = dict(status='ambiguous')
    assert settle(s, img, 390, 606) is None
    assert not s.bounds


@pytest.mark.parametrize('side,kind,x,feet,end_x,end_feet', [
    ('right', 'up', 748, 606, 846, 546),
    ('left', 'down', 848, 546, 748, 606),
])
def test_linked_crossing_needs_fresh_settled_landing(side, kind, x, feet, end_x, end_feet):
    pipe, s = mapped()
    img = _canvas()
    pipe.route.home = feet
    pipe.search.direction = side
    s.atlas.locate = Mock(return_value=dict(status='ok', offset=[549, 0]))
    mover = pipe.route.ledge
    def observe(x, y):
        ref = settle(s, img, x, y)
        return _base_row(x, ref.left, ref.right, y, facing=side)

    first = observe(x, feet)
    assert not mover.step_idle(pipe, pipe.route, first, img, 1., (), None)
    second = observe(x, feet)
    assert mover.step_idle(pipe, pipe.route, second, img, 1.1, (), None)
    assert second['reason'] == 'ledge_hop_' + kind

    unconfirmed = observe(end_x, end_feet)
    s.location = dict(status='coast')
    mover.step_active(pipe, pipe.route, unconfirmed, 1.3)
    assert mover.stable_count == 0
    for i in range(mover.cfg['stable_frames']):
        row = observe(end_x, end_feet)
        mover.step_active(pipe, pipe.route, row, 1.4+i*.05)
    assert row['reason'] == 'ledge_landed'
    assert pipe.route.home == end_feet
    assert mover.successes == 1


def test_mapped_tall_riser_at_recorded_failed_distance_approaches():
    pipe, s = mapped()
    img = _canvas()
    s.atlas.locate = Mock(return_value=dict(status='ok', offset=[549, 0]))
    assert settle(s, img, 716, 606)
    for t in (1., 1.1):
        row = _base_row(716, 0, 800, 606)
        pipe.route.ledge.step_idle(pipe, pipe.route, row, img, t, (), None)
    assert row['reason'] == 'ledge_approach'
    assert row['ledge_candidate']['distance'] == 84
    assert row['ledge_candidate']['takeoff_max'] == 56
