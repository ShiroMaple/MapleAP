"""Read-only local patrol diagnostics. Run with python -m tools.mapleap_mcp."""
from __future__ import annotations

import base64
import json
import sys
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal

import anyio
from mcp import MCPError, types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.version import __version__

if TYPE_CHECKING:
    from src.telemetry.reader import Monitor


RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
MAX_SEQ = 2**53 - 1  # Sequence numbers must round-trip through JSON clients.


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Status(_Arguments):
    """Inspect current patrol state, freshness, vitals and the latest decision and receipt.
    Omit run_id to discover the available run. Select an explicit ID if ambiguous."""

    run_id: RunId | None = None


class _Screenshot(_Arguments):
    """Read one recent PNG shared in More → MCP image access. Default is the minimap.
    Only request 'game' if the user permits the full game window, including chat.
    Never starts capture. Check status and age_ms. There is no fallback to the desktop."""

    region: Literal["minimap", "game"] = "minimap"


class _Metrics(_Status):
    """Get window and whole-run timing, attacks, potion response and position recovery.
    When present, efficiency covers this segment's XP, wallet deltas, sample coverage and activity.
    Check partial and small_sample before comparing rates. A key-down alone cannot prove a hit or a heal."""

    window_sec: Literal[10, 30, 60] = 30


class _Wait(_Arguments):
    """Wait for a bounded batch of events newer than after_seq in one run.
    Continue with the returned cursor. Check for gaps and disconnection. Zero timeout polls once."""

    run_id: RunId
    after_seq: int = Field(default=0, ge=0, le=MAX_SEQ)
    timeout_sec: float = Field(default=10.0, ge=0, le=30)
    limit: int = Field(default=20, ge=1, le=50)


class _Explain(_Arguments):
    """Inspect the evidence around a retained event using its sequence number, not its frame."""

    run_id: RunId
    seq: int = Field(gt=0, le=MAX_SEQ)


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(is_error=True, content=[types.TextContent(type="text", text=message)])


def create_server(monitor: Monitor, *, images=False) -> Server:
    """Bind a fixed allowlist of reader operations. No resources or control channel."""
    operations = {
        "get_status": (_Status, monitor.get_status),
        "get_metrics": (_Metrics, monitor.get_metrics),
        "wait_events": (_Wait, monitor.wait_events),
        "explain_event": (_Explain, monitor.explain_event),
    }
    if images:
        from src.telemetry.view import read_view
        operations["get_screenshot"] = (_Screenshot, partial(read_view, monitor.directory))
    tools = [
        types.Tool(
            name=name,
            description=model.__doc__,
            input_schema=model.model_json_schema(),
            output_schema={"type": "object"},
            annotations=types.ToolAnnotations(
                read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
            ),
        )
        for name, (model, _) in operations.items()
    ]

    async def list_tools(context, params):
        return types.ListToolsResult(tools=tools)

    async def call_tool(context, params: types.CallToolRequestParams):
        entry = operations.get(params.name)
        if entry is None:
            raise MCPError(code=types.INVALID_PARAMS, message="Unknown observation tool.")
        model, operation = entry
        try:
            args = model.model_validate(params.arguments or {}).model_dump()
        except ValidationError:
            return _error("Invalid arguments. Check the tool schema and use a run ID from get_status.")
        try:
            if model is _Wait:
                with anyio.fail_after(args["timeout_sec"] + 1):
                    data = await operation(**args)
            else:
                # A filesystem read must not block cancellation or delivery of an event.
                data = await anyio.to_thread.run_sync(partial(operation, **args), abandon_on_cancel=True)
            png = None
            if model is _Screenshot:
                data, png = data
            if not isinstance(data, dict):
                return _error("Invalid observation response.")
            summary = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            content = [types.TextContent(type="text", text=summary)]
            if png is not None:
                content.append(types.ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png"))
            return types.CallToolResult(content=content, structured_content=data)
        except Exception:
            # Propagate cancellation (BaseException). Never return filesystem or exception details.
            return _error("Patrol observation unavailable. Retry get_status.")

    return Server(
        "mapleap", version=__version__, on_list_tools=list_tools, on_call_tool=call_tool,
        instructions="Read-only local diagnostics. Check state freshness before interpreting telemetry.",
    )


async def serve(monitor: Monitor) -> None:
    server = create_server(monitor, images=True)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main() -> int:
    try:
        from src.telemetry.reader import Monitor

        anyio.run(serve, Monitor())
    except KeyboardInterrupt:
        return 0
    except Exception:
        print("MapleAP observation service unavailable.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
