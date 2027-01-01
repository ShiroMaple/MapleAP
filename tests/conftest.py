"""Shared fixtures and platform selection for the automated tests."""

import os
import sys

import pytest

from src.version import __version__ as APP_VERSION


@pytest.fixture(scope="session", autouse=True)
def isolate_runtime_snapshots(tmp_path_factory):
    # A simulated worker must never appear in a player's live monitor.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path_factory.mktemp("observations")))
        yield


@pytest.fixture(scope="session")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from src.gui.qt_compat import QApplication

    return QApplication.instance() or QApplication([])


def pytest_collection_modifyitems(items):
    platforms = {"windows": ("win32", "Windows"), "macos": ("darwin", "macOS")}
    for item in items:
        for marker, (platform, label) in platforms.items():
            if item.get_closest_marker(marker) and sys.platform != platform:
                item.add_marker(pytest.mark.skip(reason=f"Requires {label}"))


@pytest.fixture
def trial_cli(monkeypatch, tmp_path, request):
    """Exercise the old and integrated runners with simulated capture and no game input."""
    import json
    from tools import trial_v111 as runner, trial_v132, trial_v14, trial_v15

    version = getattr(request, "param", "0.14")
    monkeypatch.setattr(runner.config, "_config", runner.config._config)
    monkeypatch.setattr(runner.config, "user_path", runner.config.user_path)

    def invoke(name, *extra, baseline=False, extra_flags=()):
        # The CLI fixtures install a simulated Quartz window. Select that
        # adapter on Windows too so tests can never look up the user's game.
        from tools import patrol_platform
        if "src.capture.macos" in sys.modules and not hasattr(sys.modules["src.capture.macos"], "__file__"):
            monkeypatch.setattr(patrol_platform, "is_windows", lambda: False)
        output = tmp_path / name
        args = ["trial", "--profile", "mscw_classic", *extra, *extra_flags]
        if "--check-loadout" not in args:
            args.extend(["--read-only", "--output", str(output)])
        assert "--execute" not in args
        monkeypatch.setattr(sys, "argv", args)
        if baseline:
            runner.main(variant=trial_v132.variant(), custom_trial=True)
        elif version == APP_VERSION:
            trial_v15.main()
        else:
            runner.main(variant=trial_v14.variant(), stationary_variant=trial_v14.stationary_variant(),
                        custom_trial=True, floor_strategy=True, default_seconds=trial_v14.DEFAULT_SECONDS)
        if "--check-loadout" in args:
            return None
        data = json.loads((output / "trial.json").read_text())
        assert data["version"] == ("0.13.2" if baseline else version)
        return data

    invoke.version = version
    return invoke
