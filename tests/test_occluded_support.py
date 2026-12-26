import cv2
import numpy as np

from src.decision.v09 import Pose
from src.scene.support import Support, TexturedSupport


def test_repeated_texture_requires_continuous_shadow_and_aligned_tiles():
    base = Support(dict(plate_offset=10, contrast=28, window=21, votes=13,
                        bridge=17, min_span=76, settle_frames=3, history=9), [])
    tile = np.random.default_rng(7).integers(1, 255, (12, 24), dtype=np.uint8)
    cfg = dict(offset=4, score=.9, pitch=90, max_tiles=3, shadow=[16, 28],
               max_gray=18, min_dark_fraction=.9)
    detector = TexturedSupport(base, cfg, tile)
    frame = np.zeros((120, 320, 3), np.uint8)
    assert detector.span(frame, 150, 60) is None
    for x in (30, 120, 210):
        frame[56:68, x:x+24] = tile[:, :, None]
    assert detector.span(frame, 150, 60) == (30, 234)
    assert detector.span(frame, 250, 60) is None
    cfg["search_down"] = 16
    for shift in (6, 11, 16):
        shifted = np.roll(frame, shift, axis=0)
        assert detector.span(shifted, 150, 60) == (30, 234)
    assert detector.span(np.roll(frame, 22, axis=0), 150, 60) is None
    frame[:, 160:180] = 255
    assert detector.span(frame, 150, 60) is None
    assert detector.span(frame, 170, 60) is None
    assert detector.span(frame, 80, 60) == (30, 144)


def test_front_fragment_never_overrides_ambiguity():
    pose = Pose.__new__(Pose)
    pose.cfg = dict(region=[0, 0, 40, 40], similarity=.76, separation=.15, front_fraction=.6)
    rng = np.random.default_rng(11)
    pose.samples = {k: rng.integers(0, 255, (40, 40), dtype=np.uint8)
                    for k in ("left", "right", "back")}
    gray = pose.samples["left"].copy()
    gray[:, 24:] = 0
    assert pose.read(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (0, 0)) == "left"
    pose.samples["right"][:, 16:] = gray[:, 16:]
    assert pose.read(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (0, 0)) is None
