"""Check the target's out-of-band public receipt before opening the pinned MCP stdio channel."""
from __future__ import annotations

import argparse
import asyncio
import base64
import ipaddress
import json
import os
from pathlib import Path
import re

from tools.mapleap_diagnose import collect_server, export


def public_key(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI[A-Za-z0-9+/]{43}", value):
        raise ValueError("Expected one Ed25519 public key")
    decoded = base64.b64decode(value.split()[1], validate=True)
    if not decoded.startswith(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20") or len(decoded) != 51:
        raise ValueError("Invalid public identity")
    return value


def receipt_data(receipt, original, identity):
    for key in ("schema", "host", "reader", "observer_sha256"):
        if receipt[key] != original[key]:
            raise ValueError("Receipt differs from invitation: " + key)
    if receipt["schema"] != 1 or receipt["port"] != 22:
        raise ValueError("Unexpected protocol or port")
    for field in ("host", "reader"):
        addr = ipaddress.IPv4Address(receipt[field])
        if str(addr) != receipt[field] or not addr.is_private or addr.is_unspecified or addr.is_loopback:
            raise ValueError("Unexpected host address")
    username = receipt["account"]
    if not isinstance(username, str) or not re.fullmatch(r"[\w.-][\w. -]{0,63}", username):
        raise ValueError("Unexpected Windows login name")
    client = public_key(original["public_key"])
    local = " ".join(identity.with_name(identity.name+".pub").read_text("ascii").split()[:2])
    if client != local or client != receipt["client_key"] or not identity.is_file():
        raise ValueError("SSH key mismatch")
    key = public_key(receipt["host_key"])
    if key == client:
        raise ValueError("Host and user keys must be independent")
    return f'{receipt["host"]} {key}\n'


def pin(path, text):
    if path.is_symlink():
        raise ValueError("Unexpected host pin link")
    try:
        with path.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(text)
    except FileExistsError:
        if path.read_text("ascii") != text:
            raise ValueError("The host identity changed. Check the target computer.")


def arguments(receipt, identity, known_hosts):
    hosts = known_hosts.absolute().as_posix()
    if any(c in hosts for c in ('"', "%", "\n", "\r")):
        raise ValueError("Unsupported local host file path")
    return [
        "-T", "-F", "none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "GlobalKnownHostsFile=none", "-o", f'UserKnownHostsFile="{hosts}"',
        "-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes",
        "-o", "IdentityAgent=none", "-o", "IdentitiesOnly=yes", "-o", "PreferredAuthentications=publickey",
        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
        "-b", receipt["reader"], "-p", str(receipt["port"]), "-i", identity.absolute().as_posix(),
        "-l", receipt["account"], receipt["host"], "mapleap-observe",
    ]


def describe(command, args, label):
    if not re.fullmatch("[a-z][a-z0-9_]*", label):
        raise ValueError("Provide a local MCP name")
    return (f"[mcp_servers.{label}]\n"
            f"command = {json.dumps(command.as_posix())}\nargs = {json.dumps(args, ensure_ascii=False)}\n"
            'enabled_tools = ["get_status", "get_metrics", "wait_events", "explain_event", "get_screenshot"]\n'
            "startup_timeout_sec = 45\ntool_timeout_sec = 45\n")


def read_local(path):
    with path.open("rb") as stream:
        data = stream.read(8193)
    if len(data) > 8192:
        raise ValueError("Unexpected file size")
    return json.loads(data.decode("utf-8-sig"))


async def fetch(receipt, command, args):
    from mcp import StdioServerParameters

    params = StdioServerParameters(command=str(command), args=args)
    async with asyncio.timeout(65):
        # First unpack on a Windows host can take longer than local queries.
        report = await collect_server(params, timeout_sec=45)
        report["source_ip"] = receipt["host"]
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("identity", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--label", default="mapleap_windows")
    args = parser.parse_args()
    receipt = read_local(args.receipt)
    pin_text = receipt_data(receipt, read_local(args.pair), args.identity)
    known = args.identity.with_name(args.identity.name + ".known_hosts")
    ssh = Path(os.environ["WINDIR"]) / "System32" / "OpenSSH" / "ssh.exe"
    if not ssh.is_file():
        raise FileNotFoundError(ssh)
    argv = arguments(receipt, args.identity, known)
    config = describe(ssh, argv, args.label)
    pin(known, pin_text)
    report = asyncio.run(fetch(receipt, ssh, argv))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(export(report, args.output_dir))
    (args.output_dir / (args.label + ".toml")).write_text(config, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
