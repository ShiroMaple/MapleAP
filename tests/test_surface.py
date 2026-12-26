from src.scene.surface import Surface


def test_ramp_shadows_and_emerging_target():
    s = Surface(0, 900, 390, 470, 520, 56)
    assert s.height(430) == 548 and s.height(-1) is None
    assert s.classify(540, 546, 180, 495, 6, 94) == "high"
    assert s.classify(540, 546, 180, 495, 6, 0) == "blocked"
    assert s.classify(540, 546, 180, 495, 6, 10) == "blocked"
    assert s.classify(540, 546, 850, 586, 6, 94) == "buried"
    assert s.classify(540, 546, 850, 564, 6, 94) == "normal"
    assert s.classify(180, 495, 540, 546, 6, 94) == "high"
    assert s.clear(540, 520, 540, 540)
    assert not s.clear(540, 520, 540, 590)
