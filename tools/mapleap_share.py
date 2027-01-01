"""Explicitly paired read-only MCP. A separate short-lived Windows tool, never the game."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from ipaddress import IPv4Address, IPv4Network
import json
from pathlib import Path
import ssl
import sys
from tempfile import TemporaryDirectory
import time

from mcp.server.stdio import stdio_server

from src.telemetry.reader import Monitor
from tools.mapleap_diagnose import metadata
from tools.mapleap_mcp import create_server

TICKET = "MapleAP-Session.json"
WAIT_LIMIT = 180
SESSION_LIMIT = 45
MAX_VALIDITY = 24 * 3600
_LOCAL = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")))


def address(value):
    ip = IPv4Address(value)
    if not isinstance(value, str) or not any(ip in subnet for subnet in _LOCAL):
        raise ValueError("Expected a private IPv4 address")
    return ip


def check(ticket, role):
    service, reader = (address(ticket[k]) for k in ("host", "reader"))
    if service.is_loopback != reader.is_loopback or (service == reader and not service.is_loopback):
        raise ValueError("Invalid paired addresses")
    if ticket.get("role") != role or ticket.get("schema") != 1:
        raise ValueError("Invalid pairing role")
    if type(ticket["port"]) is not int or not 49152 <= ticket["port"] <= 65535:
        raise ValueError("Invalid pairing port")
    if type(ticket["expires"]) is not int or not 0 < ticket["expires"] - time.time() <= MAX_VALIDITY:
        raise ValueError("Pairing expired")


def context(ticket, role):
    check(ticket, role)
    protocol = ssl.PROTOCOL_TLS_SERVER if role == "host" else ssl.PROTOCOL_TLS_CLIENT
    ctx = ssl.SSLContext(protocol)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    # No OS trust store, public CA or system-wide certificate installation.
    ctx.load_verify_locations(cadata=ticket["ca"])
    with TemporaryDirectory(prefix="MapleAP-session-") as directory:
        path = Path(directory) / "identity.pem"
        with path.open("x", encoding="ascii") as output:
            output.write(ticket["key"] + ticket["certificate"])
        ctx.load_cert_chain(str(path), password=lambda: b"")
    return ctx


class _Output:
    def __init__(self, stream):
        self.stream = stream

    async def write(self, text):
        self.stream.write(text.encode("utf-8"))

    async def flush(self):
        await self.stream.drain()


@asynccontextmanager
async def streams(reader, writer):
    # Use the MCP SDK's normal JSON lines framing on an authenticated stream.
    try:
        async with stdio_server(stdin=reader, stdout=_Output(writer)) as pipes:
            try:
                yield pipes
            finally:
                writer.close()
    finally:
        writer.close()
        with suppress(OSError, TimeoutError):
            await asyncio.wait_for(writer.wait_closed(), 2)


class _SessionMonitor(Monitor):
    """Metadata is fixed by the host. The client cannot supply a path."""

    def __init__(self, directory, root):
        super().__init__(directory)
        self._info = metadata(directory, root)

    def get_status(self, run_id=None):
        status = super().get_status(run_id)
        if run_id is None:
            status = dict(status, diagnostic=self._info)
        return status


async def serve_once(ticket, directory, root, *, ready=None):
    tls = context(ticket, "host")
    seen = asyncio.Event()
    active = None

    def accepted(reader, writer):
        nonlocal active
        if (seen.is_set() or writer.get_extra_info("peername")[0] != ticket["reader"]
                or time.time() >= ticket["expires"]):
            writer.close()
            return
        seen.set()
        active = reader, writer

    server = await asyncio.start_server(
        accepted, ticket["host"], ticket["port"], limit=16 * 1024,
        ssl=tls, ssl_handshake_timeout=4, ssl_shutdown_timeout=2, backlog=2)
    try:
        if ready:
            ready()
        await asyncio.wait_for(seen.wait(), min(WAIT_LIMIT, ticket["expires"] - time.time()))
        server.close()
        reader, writer = active
        async with asyncio.timeout(min(SESSION_LIMIT, ticket["expires"] - time.time())):
            monitor = await asyncio.to_thread(_SessionMonitor, directory, root)
            service = create_server(monitor)
            async with streams(reader, writer) as (incoming, outgoing):
                await service.run(incoming, outgoing, service.create_initialization_options())
    finally:
        server.close()
        if active:
            active[1].close()
        with suppress(TimeoutError):
            await asyncio.wait_for(server.wait_closed(), 3)


def main():
    from src.telemetry.storage import observation_dir
    from tools.mapleap_diagnose import collect, export

    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    try:
        with (root / TICKET).open("rb") as f:
            raw = f.read(16385)
        if len(raw) > 16384:
            raise ValueError
        ticket = json.loads(raw)
        check(ticket, "host")
        print("MapleAP 单次只读诊断")
        print(f'本机 {ticket["host"]}  仅接受配对电脑 {ticket["reader"]} 的一次连接。')
        print("允许查询运行状态、指标、事件和当前目录已知启动错误的类别。")
        print("不发送截图、原始日志、角色名或按键配置。不会控制游戏或修改防火墙。")
        print("等待上限 3 分钟，连接后最长 45 秒。关闭窗口可提前退出。")
        if input("输入 Y 并回车允许本次连接，直接回车取消。 ").strip().lower() != "y":
            return 0
        directory = observation_dir()
        try:
            asyncio.run(serve_once(ticket, directory, root,
                                   ready=lambda: print("[ready] 正在等待已配对的电脑连接…", flush=True)))
            print("本次只读连接已结束。")
        except Exception:
            print("本次连接未完成。无需更改防火墙，可改用本地报告。")
            report = asyncio.run(collect(directory, root))
            try:
                print(export(report, root))
            except OSError:
                print(export(report, Path.home()))
            return 1
        return 0
    except (ValueError, TypeError, KeyError, OSError, EOFError):
        print("请在指定电脑上解压后使用有效配对文件。未建立连接。")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if sys.stdin and sys.stdin.isatty():
            with suppress(EOFError, KeyboardInterrupt):
                input("按回车关闭。")


if __name__ == "__main__":
    raise SystemExit(main())
