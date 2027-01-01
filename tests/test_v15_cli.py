"""Validate only offline modes, including every copyable documented launch command."""
from pathlib import Path
import re
import shlex
import sys
from unittest.mock import Mock

import pytest

from src.decision.v09 import ROOT
from tools import trial_v111, trial_v15


@pytest.fixture
def check(monkeypatch, capsys, tmp_path):
    cap = Mock(side_effect=AssertionError("offline checks must not touch capture"))
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setattr(trial_v111, "wait_for_plate", cap)
    output = tmp_path / "no-output"
    user = trial_v111.config.user_path
    initial = trial_v111.config.raw

    def invoke(flags, success=True):
        assert "--execute" not in flags and "--read-only" not in flags
        monkeypatch.setattr(sys, "argv", [
            "trial", *flags, "--check-loadout", "--output", str(output)
        ])
        if success:
            trial_v15.main()
        else:
            with pytest.raises(SystemExit) as error:
                trial_v15.main()
            assert error.value.code == 1
        assert not output.exists()
        assert trial_v111.config.user_path == user
        assert trial_v111.config.raw == initial
        cap.assert_not_called()
        return capsys.readouterr()

    return invoke


def test_documented_commands_validate_offline(check):
    commands = re.findall(r"```bash\n(.*?)```", (ROOT / "ASSASSIN_RUN.md").read_text(), re.S)
    assert len(commands) == 7
    for line in commands:
        tokens = shlex.split(line.replace("\\\n", " "))
        assert tokens[0] == "cd" and Path(tokens[1]).name == "MapleAP-integration" and tokens[2] == "&&"
        assert tokens[3:6] == [".venv/bin/python", "-m", "tools.trial_v15"]
        args = tokens[6:]
        assert args.count("--execute") == 1
        args.remove("--execute")
        assert args.pop(-2) == "--output"
        assert args.pop().startswith("build/assassin/")
        result = check(args)
        assert "verified / verified" in result.out and "dark_sight" in result.out
        expected = "关闭" if "--stationary" in args else "开启"
        assert f"预测权限 {expected}" in result.out


@pytest.mark.parametrize("args,expected", [
    ("--job magician", "预测权限 关闭"),
    ("--job magician --character shiftgolf --predict-attacks", "预测权限 开启"),
    ("--job magician --attack-reach 245", "245 px"),
    ("--job magician --stationary", "预测权限 关闭"),
    ("--job magician --combat walk", "预测权限 关闭"),
    ("--job assassin --attack-key jump+a --combat timed", "预测权限 关闭"),
    ("--job magician --floor-strategy paired", "预测权限 关闭"),
    ("--job assassin --attack-key ctrl --no-predict-attacks", "预测权限 关闭"),
    ("--job assassin --attack-key jump+ctrl", "显式试跑"),
    ("--job assassin --attack-key jump+a --predict-attacks --one-shot", "秒杀模式已开启"),
])
def test_offline_summary(check, args, expected):
    assert expected in check(["--profile", "mscw_classic", *args.split()]).out


@pytest.mark.parametrize("args", [
    "--job magician --character assassin_main",
    "--job magician --stationary --combat timed",
    "--job assassin --combat walk --predict-attacks",
    "--job magician --attack-key jump+a",
    "--job assassin --attack-key a",
    "--job assassin --attack-key jump+a --stationary --predict-attacks",
    "--job assassin --attack-key jump+a --one-shot",
    "--job assassin --attack-key jump+a --attack-reach 30",
])
def test_bad_choices_are_rejected_offline(check, args):
    assert check(["--profile", "mscw_classic", *args.split()], success=False).err.strip()
