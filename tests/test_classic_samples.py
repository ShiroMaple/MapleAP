"""CN-only local enrollment, review and live evidence. No game I/O."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core import player_samples as store
from src.core.config import config
from src.gui.patrol_theme import MAPLE
from src.gui.player_samples import PlayerSampleDialog, label
from src.gui.qt_compat import QtWidgets as W
from src.vision import classic_hud, stat_checker
from src.vision.classic_facing import ClassicFacing
from src.vision.classic_player import ClassicPlayerLocator
from src.vision.player_identity import PlayerIdentity
from src.vision.player_samples import SampleError, SampleSet
from tests.test_classic_console_v191 import desktop_env, win
from tests.test_classic_player import (_draw_hud_name, _draw_name, _expected_feet,
                                       _make_base_client, _wrap_native_window)


WHO = PlayerIdentity("飞侠", "HeroCN", "thief")


@pytest.fixture
def profile(tmp_path, monkeypatch):
    profile = config.profile_data("classic_cn")
    monkeypatch.setattr(store, "get_runtime_root", lambda: str(tmp_path / "本机"))
    identity = profile["vision"]["player_identity"]
    job_height = (identity["job_box"][3] + 2 * identity["ocr_pad_px"]) * identity["ocr_scale"]

    def ocr(image, **_):
        text = WHO.job_text if image.shape[0] == job_height else WHO.name
        return [stat_checker.OcrTextBox(text=text, score=.99, x1=0, y1=0, x2=40, y2=10)]

    monkeypatch.setattr(classic_hud, "_run_ocr", ocr)
    return profile


def _frame(profile, pose=0, *, name=WHO.name, duplicate=False, x=None):
    image = _make_base_client(profile)
    jx, jy, *_ = profile["vision"]["player_identity"]["job_box"]
    _draw_name(image, "Job", jx + 4, jy + 3)
    _draw_hud_name(image, profile, name)
    center = image.shape[1] // 2
    y = image.shape[0] // 2
    pill = (55, 55, 55)
    box = _draw_name(image, name, center if x is None else x, y, pill_bg=pill)
    if duplicate:
        _draw_name(image, name, center // 2, y, pill_bg=pill)
    cx, cy = _expected_feet(box, profile)
    l, t, r, b = profile["vision"]["classic_player"]["local_calibration"]["pose_box"]
    patch = image[cy+t:cy+b, cx+l:cx+r]
    patch[:] = np.random.default_rng(pose).integers(0, 130, patch.shape, dtype=np.uint8)
    return image


def _enroll(profile):
    samples = SampleSet(profile, {})
    for index, side in enumerate(store.POSES):
        samples.take(_frame(profile, index), side)
    return samples, samples.save()


def test_cn_samples_require_unique_plate_and_consistent_character(profile, monkeypatch):
    samples = SampleSet(profile, {WHO.job: "foreign_preset"})
    assert samples.characters[WHO.job] is None
    left = _frame(profile)
    with pytest.raises(SampleError, match="sample_size"):
        samples.take(left[::2, ::2])
    with pytest.raises(SampleError, match="sample_no_plate"):
        samples.take(_frame(profile, duplicate=True))
    with pytest.raises(SampleError, match="sample_edge"):
        samples.take(_frame(profile, x=1))
    sample = samples.take(_wrap_native_window(left, profile), "left")
    assert sample.album == store.Album("classic_cn", WHO.job, WHO.name)
    assert sample.position and sample.avatar.size < left.size
    with pytest.raises(SampleError, match="similar"):
        samples.take(left, "right")
    # Even if OCR returns the original name, a different actual glyph must fail.
    with pytest.raises(SampleError, match="sample_mismatch"):
        samples.take(_frame(profile, 1, name="HeroCQ"), "right")
    monkeypatch.setattr(classic_hud, "_read_identity", lambda *_: ("侠客", "bandit", WHO.name))
    with pytest.raises(SampleError, match="sample_mismatch"):
        samples.take(_frame(profile, 1), "right")
    monkeypatch.setattr(classic_hud, "_read_identity", lambda *_: ("", "", ""))
    with pytest.raises(SampleError, match="sample_unread"):
        samples.take(left)
    with pytest.raises(SampleError, match="sample_incomplete"):
        samples.save()
    assert set(samples.poses) == {"left"} and not sample.album.directory.exists()


def test_verified_avatar_can_check_pose_without_forging_a_plate_score(profile):
    from src.decision.position_fusion import PositionFusion
    from src.vision.position_observation import PositionVision

    _enroll(profile)
    left = _frame(profile)
    player = ClassicPlayerLocator(left, profile).locate(left)
    facing = ClassicFacing(profile, WHO)
    tracker = PositionFusion(profile["classic_patrol"]["pixels_per_minimap_px"],
                             stationary=True, vision=PositionVision.classic(profile))
    tracker.observe(0., screen=(player.x, player.y), marker=(40, 20), same_map=True,
                    offset=(0, 0), frame=left)
    hidden = left.copy()
    hidden[player.y:player.y+26] = 0
    assert ClassicPlayerLocator(left, profile).locate(hidden) is None
    def read(at, identity):
        return tracker.observe(at, screen=None, marker=(40, 20), same_map=True, frame=hidden,
                               offset=(0, 0), visual=True, identity=identity)
    projection = read(.1, False)
    hit = read(.2, True)
    assert projection.source == "marker_camera" and facing.read_avatar(hidden, projection) is None
    assert hit.source == "marker_avatar" and not hit.can_transfer
    assert facing.read_avatar(hidden, hit) == "left"
    assert facing.read(hidden, replace(player, score=0)) is None
    assert facing.read_avatar(_frame(profile, name="Other"), hit) is None
    assert facing.read_avatar(hidden, read(.6, True)) is None


def test_cn_facing_requires_current_hit_and_verified_distinct_views(profile, monkeypatch):
    assert not ClassicFacing(profile, WHO).available
    pack, saved = _enroll(profile)
    assert saved.complete and saved.album.directory.parent.name == "classic_cn"
    assert not ClassicFacing(profile, replace(WHO, job="bandit")).available
    assert not ClassicFacing(profile, replace(WHO, name="Other")).available
    assert not ClassicFacing(config.profile_data("mscw_classic"), WHO).available
    assert not list(store.available_portraits(config.profile_data("mscw_classic"), {WHO.job}))
    assert list(store.available_portraits(profile, {WHO.job})) == [saved]
    facing = ClassicFacing(profile, WHO)
    assert facing.available
    left = _frame(profile)
    locator = ClassicPlayerLocator(left, profile)
    player = locator.locate(left)
    assert player is not None
    with monkeypatch.context() as patch:
        patch.setattr(classic_hud, "_run_ocr", lambda *_a, **_k: pytest.fail("per-frame OCR"))
        for seed, direction in enumerate(("left", "right", None, None)):
            frame = _wrap_native_window(_frame(profile, seed), profile)
            assert facing.read(frame, locator.locate(frame)) == direction
        assert facing.read(left, None) is None
        assert facing.read(left, replace(player, x=0)) is None
        assert facing.read(left, replace(player, score=0)) is None
        assert facing.read(left[::2, ::2], player) is None
        changed = left.copy()
        _draw_hud_name(changed, profile, "HeroCQ")
        assert facing.read(changed, player) is None
        changed = left.copy()
        x, y, w, h = profile["vision"]["player_identity"]["job_box"]
        changed[y:y+h, x:x+w] = 0
        assert facing.read(changed, player) is None
        _draw_name(changed, "Next", x + 4, y + 3)
        assert facing.read(changed, player) is None
        assert facing.read(left, player) == "left"
    pack.take(_frame(profile, 4), "left")
    newer = pack.save()
    assert newer != saved and facing.read(left, player) == "left"
    assert ClassicFacing(profile, WHO).read(left, player) is None
    newer.path("right").write_bytes(b"corrupt")
    assert not ClassicFacing(profile, WHO).available


def test_cn_dialog_capture_png_and_offline_review(qapp, profile, monkeypatch, tmp_path):
    frame = _frame(profile)
    dialog = PlayerSampleDialog(None, profile, {}, lambda: frame, MAPLE)
    assert dialog.name.text().startswith(WHO.name) and dialog.keys.text() == label("no_input")
    assert dialog.commit.text() == label("save_plate") and not dialog.commit.isEnabled()
    dialog.confirm.click()
    dialog.commit.click()
    plate = dialog.saved
    assert not plate.complete and not ClassicFacing(profile, WHO).available
    dialog = PlayerSampleDialog(None, profile, {}, lambda: None, MAPLE, character=plate.album.character)
    assert dialog.samples.identity.album == plate.album and not dialog.samples.poses
    assert dialog.albums.currentData() == plate.album.character
    path = tmp_path / "中文原图.png"
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *_: (str(path), "PNG"))
    for index, side in enumerate(store.POSES):
        path.write_bytes(cv2.imencode(".png", _frame(profile, index))[1].tobytes())
        dialog.pick(side)
        assert not dialog.commit.isEnabled() and not dialog.albums.isEnabled()
        dialog.confirm.click()
        assert dialog.commit.isEnabled() == (index == len(store.POSES)-1)
    dialog.commit.click()
    assert dialog.saved.complete and ClassicFacing(profile, WHO).available
    review = PlayerSampleDialog(None, profile, {}, lambda: None, MAPLE)
    assert not review.samples.identity and not review.albums.isHidden()
    review.albums.setCurrentIndex(1)
    review.albums.activated.emit(1)
    assert set(review.samples.poses) == set(store.POSES)
    review.take("right", _frame(profile, 6))
    review.confirm.click()
    review.commit.click()
    assert review.saved != dialog.saved
    history = PlayerSampleDialog(None, profile, {}, lambda: frame, MAPLE)
    assert history.history.count() == 2
    history._restore(1 - history.history.currentIndex())
    assert not history.confirm.isChecked()
    history.reject()
    assert store.read_portrait("classic_cn", plate.album.character) == review.saved


def test_cn_absent_or_invalid_calibration_never_uses_other_profile(profile):
    image = _frame(profile)
    _enroll(profile)
    cp = profile["vision"]["classic_player"]
    cp["local_calibration"]["separation"] = 0
    with pytest.raises(SampleError, match="sample_invalid"):
        SampleSet(profile, {}).take(image)
    assert not ClassicFacing(profile, WHO).available
    del cp["local_calibration"]
    with pytest.raises(SampleError, match="sample_unsupported"):
        SampleSet(profile, {}).take(image)
    assert not ClassicFacing(profile, WHO).available


def test_cn_console_button_saves_locally_then_requests_a_new_identity(win, profile, monkeypatch):
    captures = []
    rescans = []
    monkeypatch.setattr(win, "_sample_frame", lambda: _frame(profile))
    monkeypatch.setattr(win, "_initial_identity", lambda: rescans.append(True))

    def accept(dialog):
        assert dialog.samples.classic and dialog.samples.identity.album.name == WHO.name
        dialog.confirm.click()
        dialog.commit.click()
        captures.append(dialog.saved)
        return dialog.result()

    monkeypatch.setattr(PlayerSampleDialog, "exec", accept)
    win.sample_player.click()
    assert len(captures) == 1 and not captures[0].complete
    assert rescans and not win._sampling and not win._identity
    assert not win.transport.busy and not win.transport.starts and not win._entry.targets
