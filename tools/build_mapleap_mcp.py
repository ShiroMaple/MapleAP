"""Build and verify the standalone Windows MCP observer without the game or Qt.

In an isolated Windows Python 3.12 environment at the repository root:
    python -m pip install -r requirements-mcp.txt -c constraints-windows-x64.txt pyinstaller
    python tools/build_mapleap_mcp.py
    python tools/build_mapleap_mcp.py --verify-only
    python tools/build_mapleap_mcp.py --diagnose
    python tools/build_mapleap_mcp.py --share
    python tools/build_mapleap_mcp.py --ssh
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import monotonic, perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.telemetry.runtime import observe_run
from src.version import __version__
from tools._build_common import write_version_info_file

APP = "MapleAP-MCP"
WORK = ROOT / "build" / "mapleap-mcp"
OUTPUT = ROOT / "release" / (APP + ".exe")
EXCLUDE = (
    "PyQt6", "PySide6", "cv2", "numpy", "onnxruntime", "pynput", "pyautogui",
    "pytest", "_pytest", "tkinter", "src.capture", "src.input", "src.gui", "tools.patrol_worker",
    "src.replay", "src.earnings.session", "src.earnings.reader", "src.earnings.offline",
    "src.earnings.wallet", "src.earnings.history", "src.earnings.settlement", "src.earnings.ledger",
)


def build(*, name=APP) -> Path:
    entry = {APP: "mapleap_mcp.py", "MapleAP-Diagnose": "mapleap_diagnose.py",
             "MapleAP-Share": "mapleap_share.py", "MapleAP-MCP-SSH": "mapleap_ssh.py"}[name]
    work = WORK.parent / name.lower()
    work.mkdir(parents=True, exist_ok=True)
    stage = work / "dist"
    version_file = write_version_info_file(
        str(work / "version.txt"), name, "SRMP", __version__, (*map(int, __version__.split(".")), 0),
        "MapleAP read-only patrol observer",
    )
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
        "--onefile", "--console", "--noupx", "--name", name, "--paths", str(ROOT),
        "--specpath", str(work), "--workpath", str(work / "work"), "--distpath", str(stage),
        "--version-file", version_file, "--icon", str(ROOT / "resources" / "icons" / "MSAP.ico"),
        "--recursive-copy-metadata", "mcp", "--collect-data", "jsonschema_specifications",
        "--hidden-import", "anyio._backends._asyncio",
    ]
    for module in EXCLUDE:
        args.extend(("--exclude-module", module))
    # Keep PyInstaller's --clean strictly separate from the desktop build.
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=str(work / "cache"))
    subprocess.run([*args, str(ROOT / "tools" / entry)], cwd=ROOT, env=env, check=True)
    return stage / (name + ".exe")


def _require(check, message):
    if not check:
        raise RuntimeError(message)


def inspect_bundle(exe: Path):
    from PyInstaller.archive.readers import CArchiveReader

    data = exe.read_bytes()
    _require(b'level="asInvoker"' in data and b"requireAdministrator" not in data,
             "MCP must run with the caller's normal privileges")
    _require(f"v{__version__}".encode("utf-16le") in data, "Unexpected file version")
    archive = CArchiveReader(str(exe))
    modules = set(archive.open_embedded_archive("PYZ.pyz").toc)
    _require({"mcp.server", "src.telemetry.reader", "src.telemetry.effectiveness",
              "src.earnings.report", "src.earnings.activity",
              "anyio._backends._asyncio"} <= modules,
             "Missing MCP runtime modules")
    _require(not any(name == base or name.startswith(base + ".") for base in EXCLUDE for name in modules),
             "A desktop dependency leaked into the observer")
    _require(not any(name.replace("\\", "/").startswith(("config/", "assets/", "logs/", "screenshots/"))
                     for name in archive.toc), "Unexpected game data in observer")
    digest = hashlib.sha256(data).hexdigest()
    print(f"{exe.stem} v{__version__}  {len(data):,} bytes  SHA256 {digest}")
    return {"version": __version__, "sha256": digest, "bytes": len(data)}


async def check_stdio(exe: Path, directory: Path):
    from mcp import Client, StdioServerParameters

    env = {"MAPLEAP_TELEMETRY_DIR": str(directory), "MAPLEAP_TELEMETRY": "1"}
    params = StdioServerParameters(command=str(exe), cwd=directory, env=env)
    start = perf_counter()
    async with Client(params, mode="legacy", read_timeout_seconds=20) as client:
        async def call(name, **arguments):
            result = await client.call_tool(name, arguments)
            _require(not result.is_error and isinstance(result.structured_content, dict), f"{name} failed")
            _require("private-test-value" not in result.model_dump_json(), "Private data surfaced")
            _require(json.loads(result.content[0].text) == result.structured_content, "Mismatched MCP response")
            return result.structured_content

        tools = (await client.list_tools()).tools
        _require({t.name for t in tools} == {"get_status", "get_metrics", "wait_events", "explain_event", "get_screenshot"}
                 and len(tools) == 5 and all(t.annotations.read_only_hint for t in tools), "Unexpected tool catalog")
        _require((await call("get_status"))["status"] == "idle", "Expected isolated idle observer")
        startup_ms = round((perf_counter() - start) * 1000, 1)
        _require(await call("get_screenshot") == {"status": "not_shared"}, "Image sharing must default to off")
        _require((await client.call_tool("get_screenshot", {"path": "forbidden"})).is_error,
                 "Unexpected image file access")
        print(f"Idle cold start and first query {startup_ms} ms")
        with patch.dict(os.environ, env), observe_run(profile="mscw_classic", mode="patrol", execute=False) as run:
            # Exercise the numeric contract without installing any HUD or game code.
            from types import SimpleNamespace
            run.accounting = SimpleNamespace(
                finish=lambda *_: None, accept=lambda *_: None,
                report=dict(schema=1, version=__version__, id=run.run_id, profile="mscw_classic",
                            mode="patrol", execute=False, final=False, started_at=1.,
                            role_key="d"*32, name="private-test-value",
                            activity=dict(version=1, decisions=1),
                            earnings=dict(elapsed_sec=12., active_sec=11., exp_gain=107, meso=18421,
                                          meso_change=-10, trend=[dict(t=1., exp_gain=2)])))
            run.event("running", hp_pct=50., mp_pct=40.)
            async with asyncio.timeout(5):
                while True:
                    state = await call("get_status")
                    if state["status"] == "running":
                        break
                    await asyncio.sleep(.05)
            _require(state["run_id"] == run.run_id and state["execute"] is False, "Wrong run selected")
            cursor = state["seq"]
            wait = asyncio.create_task(call("wait_events", run_id=run.run_id, after_seq=cursor, timeout_sec=5))
            await asyncio.sleep(.05)
            started = perf_counter()
            run.capture()
            row = dict(frame=1, time=monotonic(), hp=48.5, mp=91, action="pause", reason="late_scan", supply="potion_hp",
                       decision_ms=270, character="private-test-value")
            run.decision(row)
            run.execution(dict(row, sent="supply_discarded"))
            events = await wait
            _require([item["kind"] for item in events["events"][:3]]
                     == ["health_low", "supply_requested", "late_scan"], "Missing simulated health or scan event")
            event_ms = round((perf_counter() - started) * 1000, 1)
            print(f"Live event delivered {event_ms} ms after publication")
            run.finish("stale_result", stop_timing={"frame": 2, "timing": {"check_age_ms": 359}})

        stopped = await call("get_status", run_id=run.run_id)
        _require(stopped["status"] == "stopped" and stopped["reason"] == "stale_result", "Missing stop")
        _require(stopped["terminal"]["frame"] == 2 and stopped["decision"]["frame"] == 1,
                 "Missing independent terminal frame")
        event = await call("explain_event", run_id=run.run_id, seq=stopped["seq"])
        _require(event["event"]["frame"] == 2 and event["event"]["timing"]["check_age_ms"] == 359,
                 "Missing unpublished stop-frame timing")
        metrics = await call("get_metrics", run_id=run.run_id)
        efficiency = metrics["efficiency"]
        earnings = efficiency["earnings"]
        _require(earnings["exp_gain"] == 107 and earnings["meso_change"] == -10 and
                 efficiency["activity"]["decisions"] == 1 and "role_key" not in efficiency and
                 "meso" not in earnings and "trend" not in earnings, "Incorrect public earnings projection")
        total = metrics["total"]
        _require(total["decisions"] == total["late_scans"] == total["hp_discarded"] == 1
                 and total["hp_sent"] == 0, "Incorrect metrics")
        hp = total["effectiveness"]["hp"]
        _require(hp["below_frames"] == hp["requests"] == 1 and hp["sent"] == hp["observed_rise"] == 0,
                 "Incorrect supply evidence")
        _require((await client.call_tool("get_status", {"path": "forbidden"})).is_error,
                 "Unexpected path access")
    return {"startup_and_query_ms": startup_ms, "simulated_event_ms": event_ms}


def check_diagnose(exe: Path, root: Path):
    from shutil import copyfile

    tool = root / exe.name
    copyfile(exe, tool)
    (root / "logs").mkdir()
    (root / "logs" / "msap.log").write_text(
        "2026-01-01 12:34:56 未能核对角色。private-test-value\n", encoding="utf8")
    env = dict(os.environ, MAPLEAP_TELEMETRY_DIR=str(root / "v1"), MAPLEAP_TELEMETRY="1")
    with patch.dict(os.environ, env), observe_run(profile="classic_cn", mode="classic", execute=False) as run:
        run.decision(dict(frame=9, reason="late_scan", character="private-test-value"))
        run.finish("stale_result", stop_timing={"frame": 10})
    subprocess.run([str(tool), "--no-pause"], env=env, cwd=root, check=True, timeout=60)
    (output,) = root.glob("MapleAP-Diagnosis-*.json")
    data = output.read_text(encoding="utf8")
    report = json.loads(data)
    state = report["runs"][0]["status"]
    _require(state["run_id"] == run.run_id and state["terminal"]["frame"] == 10, "Missing terminal event")
    _require(report["log"]["signals"][-1]["signals"] == ["identity_unmatched"], "Missing startup signal")
    _require("private-test-value" not in data, "Private data in output")


async def check_share(exe, root):
    """The release test only connects to a temporary local loopback socket."""
    from shutil import copyfile
    from tools.mapleap_pair import fetch, issue
    from tools.mapleap_share import TICKET

    tool = root / exe.name
    copyfile(exe, tool)
    server, reader = issue("127.0.0.1", "127.0.0.1")
    (root / TICKET).write_text(json.dumps(server), encoding="ascii")
    env = dict(os.environ, MAPLEAP_TELEMETRY_DIR=str(root / "v1"), MAPLEAP_TELEMETRY="1")
    with patch.dict(os.environ, env), observe_run(profile="classic_cn", mode="classic", execute=False) as run:
        run.finish("startup_failed", stop_timing=dict(phase="minimap", status="marker_missing"))
    env["PYTHONIOENCODING"] = "utf-8"
    process = await asyncio.create_subprocess_exec(
        str(tool), cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        async with asyncio.timeout(75):
            process.stdin.write(b"Y\n")
            await process.stdin.drain()
            # The release executable announces readiness only after a successful bind.
            await process.stdout.readuntil(b"[ready]")
            report = await fetch(reader)
            await process.wait()
        _require(process.returncode == 0 and report["selection"]["run_id"] == run.run_id,
                 "Paired loopback check failed")
        _require(report["runs"][0]["status"]["terminal"]["status"] == "marker_missing",
                 "Missing preflight detail")
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


def main():
    parser = argparse.ArgumentParser(description="Build or verify the separate read-only MapleAP MCP executable.")
    parser.add_argument("--verify-only", action="store_true", help="Check release/MapleAP-MCP.exe without rebuilding")
    parser.add_argument("--output-dir", type=Path, help="Stage a versioned observer without replacing an active one")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose", action="store_const", dest="name", const="MapleAP-Diagnose",
                      help="Build the standalone local report exporter")
    mode.add_argument("--share", action="store_const", dest="name", const="MapleAP-Share",
                      help="Build the paired, short-lived MCP host")
    mode.add_argument("--ssh", action="store_const", dest="name", const="MapleAP-MCP-SSH",
                      help="Build the Windows OpenSSH stdio-only observer")
    parser.set_defaults(name=APP)
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        parser.error("Use 64-bit Windows Python")
    started = perf_counter()
    target = (args.output_dir or OUTPUT.parent).resolve() / (args.name + ".exe")
    exe = target if args.verify_only else build(name=args.name)
    result = inspect_bundle(exe)
    result["python"] = platform.python_version()
    result["dependencies"] = {name: version(name) for name in (
        "mcp", "mcp-types", "anyio", "pydantic", "tzdata", "pyinstaller", "pyinstaller-hooks-contrib",
    )}
    with tempfile.TemporaryDirectory(prefix="MapleAP-观测-") as directory:
        if args.name == "MapleAP-Share":
            asyncio.run(check_share(exe, Path(directory)))
        elif args.name == "MapleAP-Diagnose":
            check_diagnose(exe, Path(directory))
        else:
            result.update(asyncio.run(check_stdio(exe, Path(directory))))
    if not args.verify_only:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(exe, target)
    result["build_included"] = not args.verify_only
    result["elapsed_sec"] = round(perf_counter() - started, 2)
    work = WORK.parent / args.name.lower()
    work.mkdir(parents=True, exist_ok=True)
    report = work / ("verification.json" if args.verify_only else "build.json")
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Verified", target)


if __name__ == "__main__":
    main()
