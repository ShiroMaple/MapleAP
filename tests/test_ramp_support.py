"""Ramp evidence belongs to the player only, never to arbitrary landing probes."""
import numpy as np

from src.scene.support import RampSupport, Support


def ramp(ignore=()):
    base = Support(dict(plate_offset=10, contrast=28, window=11, votes=7, bridge=8,
                        min_span=48, settle_frames=3, history=5), ignore)
    tile = np.random.default_rng(4).integers(1, 255, (64, 80), dtype=np.uint8)
    options = dict(score=.8, detail_gain=8, top=0, rise=48, tolerance=4, run=[0, 80], anchors=[-35, 115])
    detector = RampSupport(base, options, tile)
    frame = np.zeros((210, 800, 3), np.uint8)
    frame[80:, 40:360] = 200
    frame[128:, 440:760] = 200
    frame[80:144, 360:440] = tile[:, :, None]
    return detector, frame


def test_incline_keeps_actual_height_and_does_not_change_landing_probes():
    detector, image = ramp()
    assert detector.span(image, 250, 80) == detector.original.span(image, 250, 80)
    for i, x in enumerate(range(336, 481, 8)):
        dy = i//2
        y = 80+round(48*min(1, max(0, (x-360)/80)))+dy
        ref = detector.update(np.roll(image, dy, axis=0), dict(state="moving", screen=(x, y+10)), (0, dy))
        if i < 2:
            assert ref is None
        else:
            assert ref.left < 100 and ref.right > 700 and ref.feet == y
            assert detector.levels == (80, 128)
    assert detector.update(image, dict(state="lost", screen=None), (0, 0)) is None
    assert detector.levels is None


def test_no_ramp_across_missing_floor_hud_or_wrong_player_height():
    detector, image = ramp()
    assert detector._ramp(image, 250, 80)
    assert detector._ramp(image, 250, 128) is None
    assert detector._ramp(image, 400, 80) is None
    masked, _ = ramp([(390, 78, 420, 120)])
    assert masked._ramp(image, 250, 80) is None
    image[:, 430:550] = 0
    assert detector._ramp(image, 250, 80) is None
    for _ in range(3):
        ref = detector.update(image, dict(screen=(250, 90), state="still"), (0, 0))
    assert ref.right < 440 and detector.levels is None


def test_overlay_clamps_visible_patrol_and_abrupt_motion_blocks_publication():
    detector, image = ramp()
    detector.options["occlusions"] = [[650, 120, 800, 150]]
    for _ in range(3):
        ref = detector.update(image, dict(state="still", screen=(250, 90)), (0, 0))
    assert ref.right == 650
    assert detector.update(image, dict(state="abrupt", screen=(250, 90)), (0, 0)) is None


def test_partial_tile_needs_same_world_anchor_and_both_flats():
    detector, image = ramp()
    detector.options["occluded_score"] = .25
    player = dict(state="moving", screen=(250, 90))
    occluded = image.copy()
    occluded[80:124, 360:440] = 0
    assert detector._ramp(occluded, 250, 80) is None
    for _ in range(3):
        detector.update(image, player, (0, 0))
    assert detector._ramp(occluded, 250, 80)
    assert detector._ramp(occluded, 250, 80, (10, 0)) is None
    occluded[:, 440:] = 0
    assert detector._ramp(occluded, 250, 80) is None
