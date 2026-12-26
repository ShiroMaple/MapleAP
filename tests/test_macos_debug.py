"""The CLI permission diagnostic performs read-only native checks."""

import json
import sys

import pytest


pytestmark = pytest.mark.macos


@pytest.mark.parametrize("screen, keyboard", [(True, True), (True, False), (False, False)])
def test_permission_diagnostic_does_not_request_access(monkeypatch, capsys, screen, keyboard):
    import Quartz
    from src import main

    def unexpected_request():
        pytest.fail("Reading permissions must not request access")

    monkeypatch.setattr(Quartz, "CGPreflightScreenCaptureAccess", lambda: screen)
    monkeypatch.setattr(Quartz, "CGPreflightPostEventAccess", lambda: keyboard)
    monkeypatch.setattr(Quartz, "CGPreflightListenEventAccess", lambda: not keyboard)
    monkeypatch.setattr(Quartz, "CGRequestListenEventAccess", unexpected_request)
    monkeypatch.setattr(Quartz, "CGRequestScreenCaptureAccess", unexpected_request)
    monkeypatch.setattr(Quartz, "CGRequestPostEventAccess", unexpected_request)
    monkeypatch.setattr(sys, "argv", ["MSAP Debug", "--permissions"])

    assert main.main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "screen_recording": screen, "keyboard_control": keyboard, "input_monitoring": not keyboard,
    }
