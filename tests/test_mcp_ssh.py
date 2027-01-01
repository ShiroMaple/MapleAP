"""Offline receipt, packaging and forced-command boundaries. Does not change sshd."""
import asyncio
import base64
import json
from pathlib import Path
import tomllib
from zipfile import ZipFile

import pytest

from tools.mapleap_ssh_client import arguments, describe, pin, receipt_data
from tools.package_mapleap_ssh import package


def _test_public(byte):
    # Placeholder public blobs for parser tests, not identities used to log in.
    data = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + bytes((byte,)) * 32
    return "ssh-ed25519 " + base64.b64encode(data).decode("ascii")


@pytest.fixture
def setup_files(tmp_path):
    binary = tmp_path / "read-only.exe"
    binary.write_bytes(b"not an executable")
    identity = tmp_path / "id"
    identity.write_text("PRIVATE MATERIAL SHOULD STAY LOCAL", encoding="ascii")
    public = tmp_path / "id.pub"
    public.write_text(_test_public(1) + " ignored name\n", encoding="ascii")
    setup = Path(__file__).resolve().parents[1] / "tools/MapleAP-SSH.ps1"
    output = package("192.168.0.21", "192.168.0.22", public, tmp_path / "setup.zip",
                     observer=binary, installer=setup)
    with ZipFile(output) as z:
        assert set(z.namelist()) == {"Install.cmd", "Remove.cmd", "MapleAP-SSH-Pair.json",
                                     "MapleAP-MCP-SSH.exe", "MapleAP-SSH.ps1", "安装说明.txt"}
        assert not any(b"PRIVATE MATERIAL" in z.read(name) for name in z.namelist())
        instructions = z.read("安装说明.txt").decode("utf-8-sig")
        assert "MCP 画面授权" in instructions and "默认不共享" in instructions and "升级" in instructions
        pair = json.loads(z.read("MapleAP-SSH-Pair.json"))
    assert pair["public_key"] == _test_public(1)
    ready = dict(pair, port=22, account="demo user", client_key=pair["public_key"], host_key=_test_public(2))
    del ready["public_key"]
    return pair, ready, identity


def test_valid_public_receipt_and_no_implicit_trust(tmp_path, setup_files):
    pair, ready, identity = setup_files
    line = receipt_data(ready, pair, identity)
    known = tmp_path / "test hosts"
    pin(known, line)
    pin(known, line)
    with pytest.raises(ValueError, match="host identity changed"):
        pin(known, line.replace(_test_public(2), _test_public(3)))
    assert known.read_text("ascii") == line
    argv = arguments(ready, identity, known)
    assert "StrictHostKeyChecking=yes" in argv and "BatchMode=yes" in argv
    assert "ClearAllForwardings=yes" in argv and "IdentityAgent=none" in argv
    assert argv[-3:] == ["demo user", ready["host"], "mapleap-observe"]
    parsed = tomllib.loads(describe(tmp_path/"ssh.exe", argv, "mapleap_desktop"))
    settings = parsed["mcp_servers"]["mapleap_desktop"]
    assert settings["args"] == argv and settings["startup_timeout_sec"] == 45
    assert "get_screenshot" in settings["enabled_tools"]


@pytest.mark.parametrize("field,value", [
    ("host", "192.168.0.20"), ("reader", "192.168.0.23"), ("port", 2222),
    ("account", "name\nHost *"), ("host_key", _test_public(1)), ("host_key", "unknown"),
    ("client_key", _test_public(2)), ("observer_sha256", "bad")])
def test_mismatched_identity_is_rejected_before_ssh(setup_files, field, value):
    pair, ready, identity = setup_files
    with pytest.raises(ValueError):
        receipt_data(dict(ready, **{field:value}), pair, identity)


def test_public_only_package(tmp_path, setup_files):
    _, _, key = setup_files
    with pytest.raises(ValueError):
        package("192.168.1.2", "192.168.1.3", key, tmp_path/"other.zip", observer=key, installer=key)


def test_native_ssh_observer_uses_only_local_fixed_files(tmp_path, monkeypatch):
    mcp = pytest.importorskip("mcp")
    if not hasattr(mcp, "Client"):
        pytest.skip("Observer environment required")
    from tools.mapleap_ssh import _paths, SSHMonitor
    from tools.mapleap_mcp import create_server
    from tools.mapleap_diagnose import collect_server

    default = tmp_path / "observations"
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(default))
    config = tmp_path / "source.json"
    for location in ("\\\\server\\private", "../logs", "//host/a", str(tmp_path / ".." / "outside")):
        config.write_text(json.dumps(dict(schema=1, observations=location, root=location)), "utf8")
        assert _paths(tmp_path) == (default, tmp_path)
    other = tmp_path / "desktop"
    (other / "logs").mkdir(parents=True)
    log = other / "logs/msap.log"
    log.write_text("2026-12-28 10:32:48,003 未读到国服职业或角色名。名字不会导出\n", "utf8")
    config.write_text(json.dumps(dict(schema=1, root=str(other))), "utf-8-sig")
    source = SSHMonitor(*_paths(tmp_path))
    data = asyncio.run(collect_server(create_server(source)))
    assert data["selection"] == {"status": "idle"}
    assert data["log"]["signals"][0]["signals"] == ["identity_missing"]
    assert "名字不会导出" not in str(data) and str(other) not in str(data)
    assert not default.exists()
