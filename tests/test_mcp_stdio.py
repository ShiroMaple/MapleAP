"""Protocol checks for the optional MCP environment. Never open a game or real patrol."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp", reason="Install requirements-mcp.txt to test the standalone observer")
if not hasattr(mcp, "Client"):
    pytest.skip("The observer uses the official Python MCP v2 SDK", allow_module_level=True)

from tools.mapleap_mcp import create_server


RUN = "a2" * 16


class FakeMonitor:
    def __init__(self):
        self.waiting = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.calls = 0

    def get_status(self, run_id=None):
        self.calls += 1
        return {"run_id": run_id or RUN, "state": "只读", "waiting": self.waiting.is_set()}

    def get_metrics(self, run_id=None, window_sec=30):
        self.calls += 1
        return {"run_id": run_id, "window_sec": window_sec}

    def explain_event(self, run_id, seq):
        self.calls += 1
        if seq == 42:
            raise PermissionError("G:/private/character.json")
        return {"seq": seq, "run_id": run_id}

    async def wait_events(self, run_id, after_seq=0, timeout_sec=10.0, limit=20):
        self.calls += 1
        if timeout_sec == 30:
            self.waiting.set()
            try:
                await asyncio.sleep(timeout_sec)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        return {"events": [], "cursor": after_seq, "limit": limit, "seconds": timeout_sec}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_catalog_and_structured_results(mode):
    async with mcp.Client(create_server(FakeMonitor()), mode=mode) as client:
        tools = (await client.list_tools()).tools
        assert [tool.name for tool in tools] == ["get_status", "get_metrics", "wait_events", "explain_event"]
        for tool in tools:
            assert tool.annotations.read_only_hint
            assert not tool.annotations.open_world_hint
            assert not tool.annotations.destructive_hint
            assert tool.input_schema["additionalProperties"] is False
            assert tool.output_schema["type"] == "object"
        for name, args, expected in [
            ("get_status", {}, {"run_id": RUN, "state": "只读", "waiting": False}),
            ("get_metrics", {}, {"run_id": None, "window_sec": 30}),
            ("get_metrics", {"run_id": RUN, "window_sec": 10}, {"run_id": RUN, "window_sec": 10}),
            ("wait_events", {"run_id": RUN}, {"events": [], "cursor": 0, "limit": 20, "seconds": 10}),
            ("wait_events", {"run_id": RUN, "after_seq": 4, "limit": 50, "timeout_sec": 0},
             {"events": [], "cursor": 4, "limit": 50, "seconds": 0}),
            ("explain_event", {"run_id": RUN, "seq": 1}, {"run_id": RUN, "seq": 1}),
        ]:
            result = await client.call_tool(name, args)
            assert not result.is_error
            assert result.structured_content == expected == json.loads(result.content[0].text)


@pytest.mark.anyio
async def test_no_control_no_paths_and_strict_bounds():
    monitor = FakeMonitor()
    async with mcp.Client(create_server(monitor)) as client:
        with pytest.raises(mcp.MCPError) as exc:
            await client.call_tool("resume", {})
        assert exc.value.code == -32602
        for name, params in [
            ("get_status", {"path": "G:/private"}),
            ("get_status", {"run_id": "../private"}),
            ("get_status", {"run_id": RUN.upper()}),
            ("get_status", {"run_id": RUN[:-1]}),
            ("get_metrics", {"window_sec": 11}),
            ("get_metrics", {"window_sec": "30"}),
            ("wait_events", {}),
            ("wait_events", {"run_id": RUN, "timeout_sec": False}),
            ("wait_events", {"run_id": RUN, "timeout_sec": -0.1}),
            ("wait_events", {"run_id": RUN, "timeout_sec": 30.1}),
            ("wait_events", {"run_id": RUN, "limit": 0}),
            ("wait_events", {"run_id": RUN, "limit": 51}),
            ("wait_events", {"run_id": RUN, "after_seq": -1}),
            ("wait_events", {"run_id": RUN, "after_seq": True}),
            ("wait_events", {"run_id": RUN, "after_seq": 2**53}),
            ("explain_event", {"run_id": RUN, "seq": 0}),
            ("explain_event", {"run_id": RUN, "seq": 1.5}),
            ("explain_event", {"run_id": RUN, "seq": 2**53}),
        ]:
            response = await client.call_tool(name, params)
            assert response.is_error and "private" not in str(response)
        assert monitor.calls == 0
        result = await client.call_tool("explain_event", {"run_id": RUN, "seq": 42})
        assert monitor.calls == 1 and result.is_error
        assert not any(word in str(result) for word in ("private", "PermissionError", "Traceback", ".json"))


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_long_poll_is_cancellable_and_other_tools_remain_available(mode):
    monitor = FakeMonitor()
    async with mcp.Client(create_server(monitor), mode=mode, read_timeout_seconds=4) as client:
        wait = asyncio.create_task(client.call_tool("wait_events", {"run_id": RUN, "timeout_sec": 30}))
        try:
            await asyncio.wait_for(monitor.waiting.wait(), timeout=3)
            assert (await client.call_tool("get_status")).structured_content["waiting"]
        finally:
            wait.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait
        await asyncio.wait_for(monitor.cancelled.wait(), timeout=3)
        assert not (await client.call_tool("get_metrics")).is_error


@pytest.mark.anyio
async def test_real_stdio_module_entry_point(tmp_path):
    # Exercise the actual entry point with no patrol. The reader must not create its data source.
    directory = tmp_path / "观测"
    params = mcp.StdioServerParameters(
        command=sys.executable, args=["-u", "-m", "tools.mapleap_mcp"],
        cwd=Path(__file__).resolve().parents[1], env={"MAPLEAP_TELEMETRY_DIR": str(directory)},
    )
    async with mcp.Client(params, read_timeout_seconds=15) as client:
        assert {t.name for t in (await client.list_tools()).tools} == {
            "get_status", "get_metrics", "wait_events", "explain_event", "get_screenshot"}
        result = await client.call_tool("get_screenshot", {})
        assert result.structured_content == {"status": "not_shared"} and len(result.content) == 1
        result = await client.call_tool("get_status")
        assert not result.is_error and result.structured_content == {"status": "idle"}
        result = await client.call_tool("get_status", {"run_id": RUN})
        assert result.structured_content["status"] == "not_found"
    assert not directory.exists()
