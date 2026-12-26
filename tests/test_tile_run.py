import numpy as np

from src.scene.support import Support, TileRunSupport

SETTINGS = dict(plate_offset=10, contrast=255, window=21, votes=13,
                bridge=17, min_span=76, settle_frames=3, history=9)
OPTIONS = dict(offset=2, slop=2, score=.9, min_tiles=3)


def _tile():
    return np.random.default_rng(7).integers(1, 255, (10, 40), dtype=np.uint8)


def _place(frame, tile, top, xs):
    for x in xs:
        frame[top:top+10, x:x+40] = tile[:, :, None]


def test_tile_run_requires_adjacent_same_height_run_within_slop():
    tile = _tile()
    detector = TileRunSupport(Support(SETTINGS, []), OPTIONS, tile)
    frame = np.zeros((100, 360, 3), np.uint8)
    assert detector.span(frame, 100, 40) is None

    for top in (40, 42, 44):
        band = np.zeros_like(frame)
        _place(band, tile, top, (40, 80, 120))
        assert detector.span(band, 40, 40) == (40, 160)
        assert detector.span(band, 100, 40) == (40, 160)
        assert detector.span(band, 159, 40) == (40, 160)
        assert detector.span(band, 39, 40) is None
        assert detector.span(band, 160, 40) is None

    for top in (39, 45):
        band = np.zeros_like(frame)
        _place(band, tile, top, (40, 80, 120))
        assert detector.span(band, 100, 40) is None

    two_tiles = np.zeros_like(frame)
    _place(two_tiles, tile, 42, (40, 80))
    assert detector.span(two_tiles, 80, 40) is None

    mixed = np.zeros_like(frame)
    _place(mixed, tile, 40, (40, 80))
    _place(mixed, tile, 44, (120,))
    assert detector.span(mixed, 100, 40) is None

    edge_base = Support({**SETTINGS, "contrast": 28}, [])
    ledge = np.zeros_like(frame)
    ledge[40:] = 255
    expected = edge_base.span(ledge, 100, 40)
    assert expected is not None
    assert TileRunSupport(edge_base, OPTIONS, tile).span(ledge, 100, 40) == expected


def test_tile_run_stops_at_gaps_and_ignore_masks():
    tile = _tile()
    detector = TileRunSupport(Support(SETTINGS, []), OPTIONS, tile)
    frame = np.zeros((100, 360, 3), np.uint8)

    broken = frame.copy()
    _place(broken, tile, 42, (40, 80, 121))
    assert detector.span(broken, 80, 40) is None
    assert detector.span(broken, 140, 40) is None

    two_runs = frame.copy()
    _place(two_runs, tile, 42, (40, 80, 120, 161, 201, 241))
    assert detector.span(two_runs, 100, 40) == (40, 160)
    assert detector.span(two_runs, 160, 40) is None
    assert detector.span(two_runs, 200, 40) == (161, 281)

    masked = frame.copy()
    _place(masked, tile, 42, (40, 80, 120, 160, 200, 240, 280))
    masked_detector = TileRunSupport(Support(SETTINGS, [(160, 30, 200, 60)]), OPTIONS, tile)
    assert masked_detector.span(masked, 100, 40) == (40, 160)
    assert masked_detector.span(masked, 180, 40) is None
    assert masked_detector.span(masked, 260, 40) == (200, 320)


def test_continuous_tiles_are_not_evidence_of_endpoints():
    from tests.test_v14 import make_pipe

    pipe = make_pipe("same")
    frame = np.zeros((796, 1366, 3), np.uint8)
    tiles = pipe.tile_detector.tiles
    for i in range(7):
        frame[605:610, 288+i*90:378+i*90] = tiles[i % len(tiles)][:, :, None]
    assert pipe.scene.support.span(frame, 620, 606) == (288, 918)
    ref = dict(x=620, feet=606, left=288, right=918)
    assert pipe.visible_floor(frame, ref) is None
