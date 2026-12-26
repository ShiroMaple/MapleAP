import subprocess
from unittest.mock import Mock

import pytest

from src.safety import notifier

_DETACHED_KWARGS = {
    "stdin": subprocess.DEVNULL,
    "stdout": subprocess.DEVNULL,
    "stderr": subprocess.DEVNULL,
    "start_new_session": True,
    "close_fds": True,
}


def _mock_async_only(monkeypatch, popen):
    monkeypatch.setattr(notifier.sys, "platform", "darwin")
    monkeypatch.setattr(notifier.subprocess, "Popen", popen)
    monkeypatch.setattr(notifier.subprocess, "run", Mock(side_effect=AssertionError("unexpected sync run")))


@pytest.mark.parametrize("reason,sound,detail", [
    ("deadline", "Glass", "已到设定时长"),
    ("rope_lost", "Sosumi", "绳梯定位丢失"),
    ("focus", "Sosumi", "游戏窗口失去焦点"),
    ("human_required", "Sosumi", "请立即接管"),
    ("appearance_alert", None, "请人工确认"),
])
def test_stop_notice(monkeypatch, capsys, reason, sound, detail):
    popen = Mock()
    _mock_async_only(monkeypatch, popen)
    notifier.announce_stop("巡航", reason)
    output = capsys.readouterr().out
    assert detail in output and "\033[1;31m" in output and output.endswith("\033[0m\n")
    calls = popen.call_args_list
    assert all(c.kwargs == _DETACHED_KWARGS for c in calls)
    commands = [c.args[0] for c in calls]
    assert commands[0][:2] == ["/usr/bin/osascript", "-e"]
    assert detail not in commands[0][2] and reason not in commands[0][2]
    assert detail in commands[0][-1] and reason in commands[0][-1]
    assert len(commands) == (2 if sound else 1)
    if sound:
        sh_cmd = commands[1]
        assert sh_cmd[:2] == ["/bin/sh", "-c"]
        assert "1 2 3" in sh_cmd[2] and "/usr/bin/afplay" in sh_cmd[2] and '"$1"' in sh_cmd[2]
        assert sound not in sh_cmd[2]
        assert sh_cmd[4] == f"/System/Library/Sounds/{sound}.aiff"


def test_audio_failure_still_attempts_notification(monkeypatch, capsys):
    popen = Mock(side_effect=OSError())
    _mock_async_only(monkeypatch, popen)
    notifier.announce_stop("手动跳镖", "hotkey")
    assert popen.call_count == 2
    out = capsys.readouterr().out
    assert "急停" in out and "\a" in out


def test_appearance_plays_only_three_pings(monkeypatch):
    popen = Mock()
    _mock_async_only(monkeypatch, popen)
    monkeypatch.setattr(notifier.config, "get", lambda *args: True)
    notifier.announce_appearance({})
    notifier.announce_stop("巡航", "appearance_alert")
    assert all(c.kwargs == _DETACHED_KWARGS for c in popen.call_args_list)
    sound_cmds = [c.args[0] for c in popen.call_args_list if c.args[0][0] == "/bin/sh"]
    assert len(sound_cmds) == 1
    assert sound_cmds[0][4] == "/System/Library/Sounds/Ping.aiff"
    assert "1 2 3" in sound_cmds[0][2] and "/usr/bin/afplay" in sound_cmds[0][2] and '"$1"' in sound_cmds[0][2]
    assert "Ping" not in sound_cmds[0][2]


def test_mute_configs_skip_sound(monkeypatch):
    popen = Mock()
    _mock_async_only(monkeypatch, popen)
    monkeypatch.setattr(notifier.config, "get", lambda *args: False)
    notifier.announce_appearance({})
    assert popen.call_count == 0
    notifier.announce_stop("巡航", "human_required")
    assert popen.call_count == 1
    assert popen.call_args_list[0].args[0][0] == "/usr/bin/osascript"


def test_special_chars_not_interpolated(monkeypatch):
    popen = Mock()
    _mock_async_only(monkeypatch, popen)
    task = '巡航"$(touch /tmp/x)'
    sound = 'Glass"$(touch /tmp/y)'
    notifier.announce_stop(task, "deadline")
    notifier._play_stop_sound(sound)
    osascript_cmd = popen.call_args_list[0].args[0]
    assert task not in osascript_cmd[2] and task in osascript_cmd[3]
    sh_cmd = popen.call_args_list[2].args[0]
    assert sound not in sh_cmd[2]
    assert sh_cmd[4] == f"/System/Library/Sounds/{sound}.aiff"
