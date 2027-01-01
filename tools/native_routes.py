"""Build and validate native editor models on the worker, without a web server."""
from __future__ import annotations

import secrets

from src.decision.patrol_bounds import load_bounds, resolve_bounds, save_bounds, validate_bounds
from src.decision.route_map import bind_map
from src.decision.route_marks import RouteMarks, translated
from tools.patrol_bounds_editor import (BoundsReview, _build_editor_settings_payload, _encode_png_data_url,
                                        _manual_draft, _serialize_bounds)
from tools.route_channel import current_channel


def lookup(profile, character, reader, sample, settings, mode):
    """Use the matching client library even when passive capture is paused."""
    if current_channel() is None:
        return None
    binding = bind_map(profile, reader, sample)
    return RouteMarks(binding, profile, character, settings, mode) if binding is not None else None


def _display(sample, marks):
    if marks is None:
        return dict(map_source="live", alias="", viewport=None, origin=[0, 0]), sample.crop
    canvas = marks.map
    return (dict(map_source="library", alias=canvas.alias, viewport=list(canvas.viewport),
                 origin=list(canvas.origin)), canvas.image)


def _suggest(profile, sample, settings, calibration, marks):
    from src.vision.patrol_suggestion import suggest_patrol_bounds
    native = marks.map.native_sample if marks else sample
    proposal = suggest_patrol_bounds(profile, native, settings, calibration)
    bounds, path = proposal.bounds, proposal.path
    if marks and bounds:
        # A suggestion is measured against the native HUD, not against the mosaic.
        # Only a reviewed result entirely inside this canvas is usable.
        dx, dy = marks.map.native_offset
        bounds = translated(bounds, dx, dy)
        try:
            validate_bounds(sample, bounds, settings)
        except ValueError:
            return None
        path = [(x + dx, y + dy) for x, y in path]
    return dict(reason=proposal.reason, path=path, bounds=_serialize_bounds(bounds) if bounds else None)


class SinglePlan(BoundsReview):
    def __init__(self, profile, character, sample, settings, marks, suggestion):
        self.profile_name, self.character = profile, character
        self.sample, self.settings, self.marks = sample, settings, marks
        self.editor_settings = _build_editor_settings_payload(settings)
        self.height, self.width = sample.crop.shape[:2]
        self.player_x, self.player_y = map(float, sample.xy)
        self.initial_bounds = marks.load() if marks else load_bounds(profile, character, sample, settings)
        self.platform_y = self.initial_bounds.y if self.initial_bounds else self.player_y
        self._review_id = secrets.token_hex(12)
        self._draft = _manual_draft(self.player_x, self.width, self.editor_settings["min_width_px"])
        self.suggestion = _suggest(profile, sample, settings, suggestion, marks) if suggestion else None
        detail, image = _display(sample, marks)
        self.image_data_url = _encode_png_data_url(image)
        self.model = dict(self._build_state_payload(), mode="same", **detail)

    def submit(self, payload):
        candidate = self.candidate(payload)
        if "patrol_inset_px" in self.settings:
            candidate = resolve_bounds(candidate, self.settings)
            validate_bounds(self.sample, candidate, self.settings)
        check = current_channel().check_active
        check()
        if self.marks:
            self.marks.save(candidate, check)
        else:
            save_bounds(self.profile_name, self.character, self.sample, candidate, self.settings,
                        replace_current=True, check=check)
        return candidate

    def edit(self, cancelled):
        return current_channel().edit_route(self.model, self.submit, cancelled=cancelled,
                                            timeout=self.editor_settings["editor_timeout_sec"])


def edit_paired(frame, sample, plate, options, previous, save, marks, cancelled):
    from tools.paired_editor import (_build_options_payload, _is_valid_bgr, _validate_point,
                                     validate_pair_payload)
    if not _is_valid_bgr(frame):
        raise ValueError("请重新获取游戏画面。")
    px, py = _validate_point(plate, "plate")
    h, w = frame.shape[:2]
    if not (0 <= px <= w and 0 <= py <= h):
        raise ValueError("角色名牌超出游戏画面。")
    detail, image = _display(sample, marks)
    mh, mw = sample.crop.shape[:2]
    settings = _build_options_payload(options)
    for key in ("min_width_px", "max_height_tolerance_px", "max_tolerance_px", "turn_margin_px"):
        if key in options:
            settings[key] = options[key]
    model = dict(mode="paired", frame_width=w, frame_height=h, minimap_width=mw, minimap_height=mh,
                 player=dict(x=sample.xy[0], y=sample.xy[1]), plate=dict(x=px, y=py),
                 options=settings, previous=previous, frame_data_url=_encode_png_data_url(frame),
                 minimap_data_url=_encode_png_data_url(image), **detail)
    channel = current_channel()

    def submit(payload):
        pair = validate_pair_payload(payload, mw, mh)
        channel.check_active()
        save(pair)
        return pair

    return channel.edit_route(model, submit, cancelled=cancelled, timeout=settings["editor_timeout_sec"])


class LocalEditor:
    """Native dialog for standalone command-line runs that have no parent GUI pipe."""

    def check_active(self):
        from time import monotonic
        if self.cancelled and self.cancelled():
            raise RuntimeError("已中止标注。")
        if monotonic() >= self.deadline:
            raise TimeoutError("巡航标注超时。")

    def edit_route(self, model, submit, *, cancelled, timeout):
        from time import monotonic
        from src.gui.app import create_application
        from src.gui.qt_compat import QtCore, QTimer
        from src.gui.route_editor import RouteEditorDialog
        from tools.patrol_bounds_editor import EditorCancelled

        self.cancelled, self.deadline = cancelled, monotonic() + timeout
        self.check_active()
        app = create_application(["MapleAP"])
        dialog = RouteEditorDialog(app.activeWindow(), model)
        loop = QtCore.QEventLoop()
        result, errors = [], []

        def abort(error):
            errors.append(error)
            dialog.done(0)

        def poll():
            try:
                self.check_active()
            except Exception as exc:
                abort(exc)

        def save(payload):
            try:
                result.append(submit(payload))
            except TimeoutError as exc:
                abort(exc)
            except (ValueError, OSError) as exc:
                dialog.failed(str(exc))
            except Exception as exc:
                abort(exc)
            else:
                dialog.saved()

        timer = QTimer(dialog)
        timer.timeout.connect(poll)
        dialog.submitted.connect(save)
        dialog.finished.connect(loop.quit)
        dialog.show()
        timer.start(100)
        loop.exec()
        timer.stop()
        dialog.deleteLater()
        if errors:
            raise errors[0]
        if not result:
            raise EditorCancelled("已取消巡航标注。")
        return result[0]
