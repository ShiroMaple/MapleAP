"""Offline MSCW enrollment and desktop handoff. No user's screenshots or game I/O."""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.core import player_samples as store
from src.core.config import config
from src.core.player_samples import POSES, read_portrait
from src.decision import loadout, v09
from src.decision.recovery_v132 import RecoveringPlate, recovery_settings
from src.decision.v10 import V10Pose, v10_settings
from src.scene.motion import Nameplate
from src.gui.patrol_window import label
from src.gui.player_samples import PlayerSampleDialog
from src.gui.qt_compat import Qt, QtGui, QtWidgets as W
from src.vision import player_samples as samples
from src.vision.player_identity import PlayerIdentity, _line, _name_glyphs, identify_player
from tests.test_patrol_entry import HERO, gui
from tests.test_player_identity import JOBS, _shot
from tools import trial_v15


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "get_runtime_root", lambda: str(tmp_path / "用户"))
    monkeypatch.setattr(samples, "identify_player", lambda *a: PlayerIdentity("Assassin", "Example7", "assassin"))
    return config.profile_data("mscw_classic")


def _frame(profile, seed=0, *, preset=False, duplicate=False):
    # The existing HUD fixture plus a distinct set of synthetic glyphs and three
    # unrelated textures. Always derive the game regions from the tested profile.
    frame = _shot()
    cfg = profile["vision"]["player_identity"]
    line = _line(frame, cfg["name_box"])
    ink = _name_glyphs(cv2.cvtColor(line, cv2.COLOR_BGR2GRAY), cfg)[1]
    if not preset:
        ink = np.flipud(ink).copy()
    line[:] = ink[:, :, None]
    x, y, w, h = cv2.boundingRect(ink)
    glyphs = ink[y:y+h, x:x+w]
    cx, cy = frame.shape[1]//2, frame.shape[0]//2
    for center in ([cx, cx//2] if duplicate else [cx]):
        left, top = center-w//2, cy-h//2
        frame[top:top+h, left:left+w] = glyphs[:, :, None]
    l, t, r, b = cfg["local_calibration"]["search_box"]
    crop = frame[cy+t:cy+b, cx+l:cx+r]
    crop[:] = np.random.default_rng(seed).integers(0, 255, crop.shape, dtype=np.uint8)
    return frame


def _who(profile, shot, name="Example7", jobs=JOBS):
    return identify_player(shot, profile, jobs, read_line=Mock(side_effect=["Assassin", name]))


def _enroll(profile, *, full=True, preset=False):
    pack = samples.SampleSet(profile, JOBS)
    if full:
        for idx, side in enumerate(POSES):
            pack.take(_frame(profile, idx, preset=preset), side)
    else:
        pack.take(_frame(profile, preset=preset))
    record = pack.save()
    return pack, record, _who(profile, _frame(profile, preset=preset))


def test_requires_unique_world_plate_and_consistent_poses(profile, monkeypatch):
    pack = samples.SampleSet(profile, JOBS)
    shot = _frame(profile)
    assert not _who(profile, shot).matched
    for image, error in ((shot[::2, ::2], "sample_size"), (_shot(), "sample_no_plate"),
                         (_frame(profile, duplicate=True), "sample_no_plate")):
        with pytest.raises(samples.SampleError, match=error):
            pack.take(image)
    pack.take(shot, "right")
    with pytest.raises(samples.SampleError, match="sample_similar"):
        pack.take(shot, "left")
    with pytest.raises(samples.SampleError, match="sample_incomplete"):
        pack.save()
    monkeypatch.setattr(samples, "identify_player", lambda *a: PlayerIdentity("Assassin", "Another", "assassin"))
    with pytest.raises(samples.SampleError, match="sample_mismatch"):
        pack.take(_frame(profile, 1), "back")
    assert set(pack.poses) == {"right"} and not _who(profile, shot).matched
    with pytest.raises(samples.SampleError, match="sample_unsupported"):
        samples.measure(shot, config.profile_data("classic_cn"))


def test_local_templates_reach_real_patrol_and_keep_one_revision(profile):
    pack, saved, who = _enroll(profile)
    assert who.matched and who.poses_ready and who.character == saved.album.character
    assert not _who(profile, _frame(profile), "Other").matched
    assert not _who(profile, _frame(profile), jobs=()).matched
    assert not _who(dict(profile, profile_name="other"), _frame(profile)).matched
    with pytest.raises(ValueError):
        loadout.resolve(profile, "magician", who.character)
    resolved = loadout.resolve(profile, who.job, who.character, execute=True, attack_key="jump+a")
    assert set(resolved["loadout"]["templates"]) == set(store.ROLES)
    for old in ("face_crop", "plate_side", "pose_front_fraction"):
        assert old not in resolved["loadout"]["character"]
    pack.take(_frame(profile, 77), "left")
    new = pack.save()
    assert new.directory != saved.directory
    assert read_portrait(saved.album.profile, who.character) == new
    # A previously prepared run must not mix old and new orientations.
    tracker = V10Pose(v09.settings(resolved), v10_settings(resolved)["pose"])
    for idx, side in enumerate(POSES):
        frame = _frame(profile, idx)
        assert tracker.read(frame, v09.locate(frame, resolved)) == side
    restored = samples.SampleSet(profile, JOBS)
    restored.restore(saved)
    assert restored.save() == saved
    assert len(list(store.history(saved.album))) == 2
    with pytest.raises(samples.SampleError, match="sample_keep_full"):
        _enroll(profile, full=False)
    assert read_portrait(saved.album.profile, who.character) == saved
    saved.path("left").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        loadout.resolve(profile, who.job, who.character)
    with pytest.raises(ValueError):
        read_portrait(saved.album.profile, who.character, "../elsewhere")


def test_personal_head_only_recenters_search_and_never_replaces_glyphs(profile):
    _, _, who = _enroll(profile)
    resolved = loadout.resolve(profile, who.job, who.character, attack_key="jump+a")
    pose = V10Pose(v09.settings(resolved), v10_settings(resolved)["pose"])
    shot = _frame(profile)
    pos = v09.locate(shot, resolved)
    vision = resolved["vision"]
    motion = SimpleNamespace(**vision["detection"]["motion"])
    plate = Nameplate(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), pos, motion,
                      vision["player_tracker"]["glyph_min_gray"])
    settings = recovery_settings(resolved)
    tracker = RecoveringPlate(plate, settings)
    tracker.configure_head(resolved["loadout"]["character"]["head_recovery"], pose.samples)
    assert tracker.locate(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), (0, 0))[0] == pos
    l, t, r, b = plate.box()
    hidden = shot.copy()
    hidden[t:b, l:r] = 0
    with pytest.raises(v09.NameplateUnavailable):
        v09.locate(hidden, resolved)
    shift = settings.partial_search_px // 3
    shifted = (pos[0] + shift, pos[1])
    blocked = cv2.cvtColor(np.roll(hidden, shift, axis=1), cv2.COLOR_BGR2GRAY)
    assert pose.read(hidden, None) is None
    for i in range(settings.partial_confirm_frames + 1):
        assert tracker.locate(blocked, (0, 0))[0] is None
        assert tracker.head_only == (i + 1 >= settings.partial_confirm_frames)
        assert tracker.center == (shifted if tracker.head_only else pos)
    revealed = cv2.cvtColor(np.roll(shot, shift, axis=1), cv2.COLOR_BGR2GRAY)
    assert tracker.locate(revealed, (0, 0))[0] == shifted and not tracker.head_only


def test_same_glyph_outfit_can_replace_only_one_preset(profile):
    _, record, who = _enroll(profile, preset=True)
    assert who.character == record.album.character
    assert not _who(profile, _frame(profile, preset=True), jobs=JOBS * 2).matched


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_verified_id_only_reaches_selected_worker(gui, profile, mode):
    win, entry, tx = gui
    _, _, who = _enroll(profile)
    win._choose_mode(mode)
    entry.found(who)
    assert win.plan and win.plan.character == who.character
    if mode == "auto":
        assert not tx.busy and entry.arm.called
        entry.focused.emit()
    else:
        assert not entry.arm.called
    assert tx.busy
    args = tx.start_args[-1]
    assert args[args.index("--character")+1] == who.character
    assert (args[0] == "--manual-assist") == (mode == "manual")
    assert who.name in win.panel.lbl_char.text()
    body = W.QMessageBox.question.call_args.args[2]
    avatar = loadout.resolve(profile, who.job, who.character)["loadout"]["character"]
    assert avatar["keybindings"]["potion_mp"].upper() in body


def test_plate_only_never_authorizes_automatic_handoff(gui, profile, monkeypatch, capsys):
    win, entry, tx = gui
    _, _, who = _enroll(profile, full=False)
    assert who.matched and not who.poses_ready
    win.run.click()
    entry.found(who)
    assert not tx.busy and not win.plan and not entry.arm.called
    assert win.dashboard.note.text() == label("sample_manual_hint")
    win.manual.click()
    entry.found(who)
    entry.focused.emit()
    assert tx.busy and tx.start_args[-1][0] == "--manual-assist"
    entry.shortcut.emit("toggle")
    assert not win.run.isEnabled() and not tx.commands
    monkeypatch.setattr("sys.argv", ["trial", "--profile", "mscw_classic", "--job", who.job,
                                     "--character", who.character, "--check-loadout"])
    with pytest.raises(SystemExit) as exc:
        trial_v15.main()
    assert exc.value.code == 1 and "朝向" in capsys.readouterr().err


def test_dialog_capture_review_and_pending_character(gui, profile, qapp):
    win, entry, _ = gui
    entry.found(PlayerIdentity("Assassin", "Example7", "assassin"))
    assert win.dashboard.note.text() == label("sample_start_hint")
    assert win.sample_player.isEnabled()
    frame = _frame(profile)
    kwargs = (win, profile, JOBS, lambda: frame, win.appearance.theme)
    dialog = PlayerSampleDialog(*kwargs)
    assert not dialog.commit.isEnabled()
    dialog.confirm.click()
    assert dialog.commit.isEnabled()
    for idx, side in enumerate(POSES):
        dialog.take(side, _frame(profile, idx))
        assert not dialog.commit.isEnabled()
        dialog.confirm.click()
        assert dialog.commit.isEnabled() == (side == POSES[-1])
    dialog.commit.click()
    assert dialog.saved.complete
    retry = PlayerSampleDialog(*kwargs)
    assert set(retry.samples.poses) == set(POSES)
    retry.take("right", _frame(profile, 88))
    retry.confirm.click()
    retry.commit.click()
    assert retry.saved != dialog.saved
    review = PlayerSampleDialog(*kwargs)
    assert review.history.count() == 2
    review._restore(1 - review.history.currentIndex())
    assert not review.commit.isEnabled()
    review.reject()
    assert read_portrait(profile["profile_name"], retry.saved.album.character) == retry.saved
    assert win.panel.bind_character(_who(profile, frame))
    assert win.panel.bind_character(HERO)
    assert win.panel._active_job().character == HERO.character


@pytest.mark.parametrize("height", [800, 838, 948])
def test_preview_does_not_displace_settings(gui, profile, qapp, height):
    win, _, _ = gui
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.timer.stop()
    win.resize(1160, height)
    win.show()
    for _ in range(8):
        qapp.processEvents()
    before = win.settings_area.geometry()
    radio_height = win.panel.run_mode_box.height()
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    win._monitor = True
    win._picture = QtGui.QPixmap(w, h)
    win._picture.fill(QtGui.QColor("teal"))
    for i in range(18):
        win._paint_preview()
        win._sync()
        qapp.processEvents()
        assert win.scroll.verticalScrollBar().maximum() == 0
        assert win.settings_area.geometry() == before
        assert win.panel.run_mode_box.height() == radio_height
    assert win._sample_frame().shape == (h, w, 3)
    win._picture_from_worker = True
    assert win._sample_frame() is None
    win._monitor = False
