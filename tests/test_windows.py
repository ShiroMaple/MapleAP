"""Windows input integration tests."""

import pytest

from src.combat.jump_throw import JumpThrowMacroGuard
from tests.doubles import RecordingInput

pytestmark = pytest.mark.windows


def test_background_input_lparam_encoding():
    from src.input.windows import BackgroundWindowInput, SCAN_CODES

    sc_right, ext_right = SCAN_CODES["right"]
    lp_down = BackgroundWindowInput._build_lparam(sc_right, ext_right, is_up=False)
    lp_up = BackgroundWindowInput._build_lparam(sc_right, ext_right, is_up=True)

    assert ext_right is True
    assert (lp_down & (1 << 24)) != 0
    assert (lp_down & (1 << 31)) == 0
    assert (lp_up & (1 << 30)) != 0
    assert (lp_up & (1 << 31)) != 0


def test_jump_throw_macro_guard_live_win32_hook_installs_and_tears_down():
    from src.input.windows import key_name_to_vks

    rec = RecordingInput()
    guard = JumpThrowMacroGuard(
        input_provider=lambda: rec,
        is_active_fn=lambda: False,
        vk_resolver=key_name_to_vks,
        install_os_hook=True,
    )
    try:
        guard.start(enabled=True, hotkey="a")
        assert guard._pump_thread is not None and guard._pump_thread.is_alive()
        assert guard._hook_handle is not None
    finally:
        guard.stop()
        assert guard._hook_handle is None
