"""Non-blocking, process-scoped host for the native route editor."""
from __future__ import annotations

from src.gui.qt_compat import QtWidgets
from tools.route_channel import ROUTE_EVENTS


class RouteDialogHost:
    """Bind a single dialog to both the originating QProcess and worker edit."""

    def __init__(self, owner):
        self.owner = owner
        self.dialog = None
        self._session = None
        self._editor = None
        self._saving = False

    @property
    def active(self) -> bool:
        # Rejection still waits for the worker's close receipt or process exit.
        return self._session is not None

    def receive(self, packet: dict) -> bool:
        kind = packet.get("kind")
        if not isinstance(kind, str) or kind not in ROUTE_EVENTS:
            return False
        session, editor = packet.get("route_session"), packet.get("editor")
        if kind == "route_open":
            owner = self.owner
            if (session is None or session != owner.transport.route_session
                    or owner._closing or owner._locked or owner._global_stopping):
                return True
            if self.active:
                if (session, editor) != (self._session, self._editor):
                    owner._request("close")
                return True
            try:
                self._open(session, editor, packet["model"])
            except (ImportError, LookupError, ArithmeticError, ValueError, TypeError,
                    AttributeError, RuntimeError, OSError) as exc:
                owner._log(str(exc))
                owner._request("close")
        elif self.active and (session, editor) == (self._session, self._editor):
            if kind == "route_failed":
                if self.dialog is not None and self._saving:
                    self._saving = False
                    self.dialog.failed(str(packet.get("message", "")))
            else:
                self.close(saved=kind == "route_saved")
                self.owner._sync()
        return True

    def _open(self, session, editor, model):
        from src.gui.route_editor import RouteEditorDialog

        if (not isinstance(editor, str) or not editor or len(editor) > 64
                or not isinstance(model, dict) or model.get("mode") not in ("same", "paired")):
            raise ValueError("巡航标注数据无效")
        dialog = RouteEditorDialog(self.owner, model, self.owner.appearance.theme)
        self.dialog, self._session, self._editor = dialog, session, editor
        self._saving = False
        dialog.submitted.connect(lambda payload: self._submit(dialog, payload))
        dialog.rejected.connect(lambda: self._reject(dialog))
        # The console's global stop must remain clickable during editing.
        self.owner._sync()
        dialog.show()

    def _submit(self, dialog, payload):
        if dialog is not self.dialog or self._saving:
            return
        self._saving = True
        try:
            if not isinstance(payload, dict):
                raise ValueError("巡航标注数据无效")
            self._send(payload)
        except (TypeError, ValueError, RecursionError) as exc:
            self._saving = False
            dialog.failed(str(exc))

    def _reject(self, dialog):
        if dialog is not self.dialog:
            return
        self.dialog = None
        dialog.deleteLater()
        self._send(None)

    def _send(self, payload):
        transport = self.owner.transport
        if self._session != transport.route_session:
            self.close()
            return
        if not transport.send_route(self._session, self._editor, payload):
            self.owner._request("close")

    def close(self, *, saved=False):
        dialog, self.dialog = self.dialog, None
        self._session = self._editor = None
        self._saving = False
        if dialog is None:
            return
        try:
            if saved:
                was_active = dialog.isActiveWindow()
                dialog.saved()
                if was_active and self.owner.isVisible() and not self.owner._closing:
                    self.owner.raise_()
                    self.owner.activateWindow()
            else:
                # reject() may refuse while a submit is pending. A forced
                # shutdown must not leave an unclosable child or send cancel.
                dialog.blockSignals(True)
                dialog.done(QtWidgets.QDialog.DialogCode.Rejected)
        finally:
            dialog.deleteLater()
