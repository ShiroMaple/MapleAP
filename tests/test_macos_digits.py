"""Tests for macOS ANSI top-row digit keycode mapping."""

from unittest.mock import Mock, call

import pytest

pytestmark = pytest.mark.macos

ANSI_DIGIT_VKS = {
    "0": 0x1D,
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "5": 0x17,
    "6": 0x16,
    "7": 0x1A,
    "8": 0x1C,
    "9": 0x19,
}


def _make_controller(monkeypatch):
    from src.input import macos

    kb = Mock(spec=["press", "release"])
    monkeypatch.setattr(macos, "Controller", lambda: kb)
    return macos, macos.MacOSInput(), kb


def test_digit_key_down_and_key_up_use_ansi_top_row_keycodes(monkeypatch):
    macos, controller, kb = _make_controller(monkeypatch)

    for digit, vk in ANSI_DIGIT_VKS.items():
        kb.reset_mock()
        controller.key_down(digit)
        controller.key_up(digit)

        expected = macos.KeyCode.from_vk(vk)
        assert kb.mock_calls == [call.press(expected), call.release(expected)]
        pressed = kb.press.call_args.args[0]
        released = kb.release.call_args.args[0]
        assert isinstance(pressed, macos.KeyCode)
        assert pressed.vk == vk
        assert pressed.char is None
        assert isinstance(released, macos.KeyCode)
        assert released.vk == vk
        assert released.char is None


def test_digit_press_sends_down_and_up_with_ansi_keycode(monkeypatch):
    macos, controller, kb = _make_controller(monkeypatch)
    monkeypatch.setattr(macos.time, "sleep", Mock())

    controller.press(" 5 ", down_time=0.01)

    expected = macos.KeyCode.from_vk(ANSI_DIGIT_VKS["5"])
    assert kb.mock_calls == [call.press(expected), call.release(expected)]
    assert kb.press.call_args.args[0].vk == 0x17
    assert kb.press.call_args.args[0].char is None


def test_equals_avoids_numeric_keypad_even_with_aliases(monkeypatch):
    macos, controller, kb = _make_controller(monkeypatch)
    controller.checked_key_down("equals")
    controller.key_up("=")
    controller.release_all()
    expected = macos.KeyCode.from_vk(0x18)
    assert kb.mock_calls == [call.press(expected), call.release(expected)]


def test_release_all_releases_held_digits_once(monkeypatch):
    macos, controller, kb = _make_controller(monkeypatch)

    for digit in ANSI_DIGIT_VKS:
        controller.key_down(digit)

    kb.reset_mock()
    controller.release_all()

    expected = {macos.KeyCode.from_vk(vk) for vk in ANSI_DIGIT_VKS.values()}
    assert kb.press.call_count == 0
    assert kb.release.call_count == len(ANSI_DIGIT_VKS)
    released = {args.args[0] for args in kb.release.call_args_list}
    assert released == expected
    assert all(isinstance(k, macos.KeyCode) and k.char is None for k in released)

    kb.reset_mock()
    controller.release_all()
    assert kb.mock_calls == []


def test_non_digit_keys_remain_unchanged(monkeypatch):
    macos, controller, kb = _make_controller(monkeypatch)

    cases = [
        ("a", "a"),
        ("x", "x"),
        ("left", macos.Key.left),
        ("shift", macos.Key.shift),
        ("f1", macos.Key.f1),
        ("０", "０"),
        ("-", "-"),
    ]
    for raw_key, expected in cases:
        controller.key_down(raw_key)
        controller.key_up(raw_key)

    expected_calls = []
    for _, expected in cases:
        expected_calls.append(call.press(expected))
        expected_calls.append(call.release(expected))
    assert kb.mock_calls == expected_calls
