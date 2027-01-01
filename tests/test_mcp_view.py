"""Real MCP protocol tests for the permission-checked, read-only view."""
import base64
import struct
import time
from zlib import compress, crc32

import pytest

from src.telemetry import view
from src.telemetry.reader import Monitor

mcp = pytest.importorskip("mcp")
if not hasattr(mcp, "Client"):
    pytest.skip("The separate observer SDK is required", allow_module_level=True)

from tools.mapleap_mcp import create_server


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _png(width=1, height=1, *, comment=False):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc32(tag + data))

    result = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">II5B", width, height, 8, 2, 0, 0, 0))
    if comment:
        result += chunk(b"tEXt", b"comment\x00private-test-value")
    return result + chunk(b"IDAT", compress(b"\0\1\2\3")) + chunk(b"IEND", b"")


@pytest.mark.anyio
async def test_view_is_a_read_only_png_not_a_command_or_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    monitor = Monitor(tmp_path)
    async with mcp.Client(create_server(monitor), mode="legacy") as client:
        assert len((await client.list_tools()).tools) == 4  # Offline export and one-time pairing remain text only.
    async with mcp.Client(create_server(monitor, images=True), mode="legacy") as client:
        tool = (await client.list_tools()).tools[-1]
        assert tool.name == "get_screenshot" and tool.annotations.read_only_hint and not tool.annotations.open_world_hint
        for bad in ({"region": "desktop"}, {"window": 1}, {"path": "../hidden"}, {"region": None},
                    {"capture": True}, {"region": "minimap", "write": True}):
            assert (await client.call_tool(tool.name, bad)).is_error
        assert not list(tmp_path.iterdir())
        token = view.approve(tmp_path, "classic_cn", "minimap")
        grant = view.authorized(tmp_path, token, "classic_cn")
        view.publish(tmp_path, grant, "minimap", time.time(), _png())
        before = {f: f.stat().st_mtime_ns for f in tmp_path.iterdir()}
        result = await client.call_tool(tool.name, {})
        assert result.structured_content["status"] == "ok"
        assert len(result.content) == 2 and result.content[1].mime_type == "image/png"
        assert base64.b64decode(result.content[1].data) == _png()
        assert "minimap" in result.content[0].text and str(tmp_path) not in result.model_dump_json()
        result = await client.call_tool(tool.name, {"region": "game"})
        assert result.structured_content == {"status": "not_shared"} and len(result.content) == 1
        assert before == {f: f.stat().st_mtime_ns for f in tmp_path.iterdir()}
        view.revoke(tmp_path, token)
        result = await client.call_tool(tool.name, {})
        assert result.structured_content == {"status": "not_shared"} and len(result.content) == 1


def test_bad_frame_or_unapproved_source_cannot_supply_images(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    token = view.approve(tmp_path, "classic_cn", "minimap")
    grant = view.authorized(tmp_path, token, "classic_cn")
    view.publish(tmp_path, grant, "game", time.time(), _png())
    assert view.read_view(tmp_path, "game")[1] is None
    for data in (_png() + b"private-test-value", _png()[:-3], _png(comment=True), _png(10000, 10000),
                 _png(800, 800), _png()[:-1] + b"?", b"Not an image"):
        view.publish(tmp_path, grant, "minimap", time.time(), data)
        assert view.read_view(tmp_path)[1] is None
    view.publish(tmp_path, grant, "minimap", time.time(), _png())
    assert view.read_view(tmp_path)[1] == _png()
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "0")
    assert view.read_view(tmp_path)[1] is None
