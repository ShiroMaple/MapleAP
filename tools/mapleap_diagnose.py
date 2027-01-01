"""On-demand offline incident bundle. No game imports or network transport."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import stat
import sys
import time

from src.telemetry import storage
from src.telemetry.reader import Monitor
from src.telemetry.schema import TOKENS
from src.telemetry.startup import signals
from src.version import __version__

# These are identifiers, never excerpts. A console may log command lines, private
# paths, names, key mappings and free-form errors. Never copy the original text.
_ERRORS = re.compile(r"\b(ImportError|ModuleNotFoundError|OSError|TypeError|KeyError|IndexError|"
                     r"RuntimeError|ValueError|PermissionError|FileNotFoundError|AttributeError|"
                     r"AssertionError|NameError|UnicodeDecodeError|MemoryError|TimeoutError|SystemExit)\b")
_START = re.compile(r"\bMSAP v([0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}) on ")
_STAMP = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}")
_END = re.compile(r"[（(· ]([a-z][a-z_]{2,48})[）)]?\s*$")
_DIM = re.compile(r"([0-9]{2,5})[×x]([0-9]{2,5})")
_TRACE = re.compile(r'File ".+?[/\\]([a-z_]+\.py)", line ([0-9]{1,6})')
# Limit trace data to source files we know. No local directory names.
_SOURCES = frozenset(("patrol_worker.py", "patrol_window.py", "patrol_entry.py", "patrol_transport.py",
                      "classic_session.py", "classic_panel.py", "classic_actuator.py", "classic_spec.py",
                      "trial_v15.py", "patrol_assist.py", "main.py", "patrol_platform.py", "config.py",
                      "asset_pack.py", "patrol_session.py", "patrol_winpipe.py", "single_platform.py"))


def log_report(root: Path) -> dict:
    folder, path = root / "logs", root / "logs" / "msap.log"
    try:
        for p in (folder, path):
            info = p.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0):
                return {"state": "unsupported"}
        if not stat.S_ISREG(info.st_mode):
            return {"state": "unsupported"}
        limit = 512 * 1024
        with path.open("rb") as stream:
            stream.seek(max(0, info.st_size - limit))
            lines = stream.read(limit).decode("utf-8", "replace").splitlines()
    except FileNotFoundError:
        return {"state": "absent"}
    except OSError:
        return {"state": "unreadable"}
    version = when = None
    entries = []
    for line in lines:
        stamp = _STAMP.match(line)
        if stamp:
            when = stamp[0]
        start = _START.search(line)
        if start:
            version = start[1]
            entries.append({"time": when, "version": version, "signals": ["app_start"]})
            continue
        line = line[:4096]
        codes = signals(line)
        item = {}
        match = _ERRORS.search(line)
        if match:
            item["exception"] = match[1]
        if "window_size" in codes:
            item["sizes"] = [[int(w), int(h)] for w, h in _DIM.findall(line)[:2]]
        match = _TRACE.search(line)
        if match and match[1] in _SOURCES:
            item.update(source=match[1], line=int(match[2]))
        match = _END.search(line)
        if match and match[1] in TOKENS and ("停机" in line or " · " in line or "运行未完成" in line):
            item["reason"] = match[1]
        if codes or item:
            entries.append(dict(time=when, signals=codes, **item))
    return dict(state="read", version=version, last_local_time=when, signals=entries[-24:])


def metadata(directory: Path, root: Path) -> dict:
    return dict(reader_version=__version__, collected_at=datetime.now().astimezone().isoformat(),
                log=log_report(root), recent=[uid for _, uid in storage.recent(directory, time.time())[:3]])


async def collect(directory: Path, root: Path) -> dict:
    from tools.mapleap_mcp import create_server

    return await collect_server(create_server(Monitor(directory)), metadata(directory, root))


async def collect_server(server, local_info=None, *, timeout_sec=10) -> dict:
    from mcp import Client

    async with Client(server, mode="legacy", read_timeout_seconds=timeout_sec) as client:
        async def call(tool, **kwargs):
            result = await client.call_tool(tool, kwargs)
            if result.is_error or not isinstance(result.structured_content, dict):
                return {"status": "read_error"}
            return result.structured_content

        current = await call("get_status")
        info = local_info if local_info is not None else current["diagnostic"]
        report = dict(schema=1, reader_version=info["reader_version"], collected_at=info["collected_at"],
                      log=info["log"], runs=[])
        report["selection"] = {k: current[k] for k in ("run_id", "status", "runs") if k in current}
        ids = [current["run_id"]] if current.get("run_id") else []
        ids += [r["run_id"] for r in current.get("runs", []) if r.get("run_id")]
        ids.extend(info["recent"])
        for uid in list(dict.fromkeys(ids))[:3]:
            state = await call("get_status", run_id=uid)
            if not state.get("run_id"):
                continue
            run = dict(status=state)
            report["runs"].append(run)
            # A snapshot is historical as soon as it leaves this process.
            age = state.get("snapshot_age_ms")
            if isinstance(age, int):
                run["snapshot_utc"] = datetime.fromtimestamp(time.time()-age/1000, timezone.utc).isoformat()
            events = await call("wait_events", run_id=uid, after_seq=max(0, state["seq"]-30),
                                timeout_sec=0, limit=50)
            run["events"] = events
            seq = next((e["seq"] for e in reversed(events.get("events", []))
                        if e.get("kind") in ("stopping", "frame_rejected", "warning", "health_low")), state["seq"])
            if seq:
                run["explanation"] = await call("explain_event", run_id=uid, seq=seq)
            metrics = await call("get_metrics", run_id=uid, window_sec=30)
            run["metrics"] = {k: metrics[k] for k in ("status", "seq", "window", "total") if k in metrics}
    return report


def export(report, folder):
    name = "MapleAP-Diagnosis-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json"
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output = folder / name
    with output.open("x", encoding="utf-8") as stream:
        stream.write(data)
    return output


def main():
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    print("MapleAP 只读诊断  v" + __version__)
    print("仅在本机查询最近三轮和同目录日志的错误类别。不操控游戏，不上传文件。")
    try:
        report = asyncio.run(collect(storage.observation_dir(), root))
        for row in report["runs"]:
            state = row["status"]
            print(row.get("snapshot_utc", ""), state["profile"], state["mode"], state["status"], state["reason"] or "")
        if not report["runs"]:
            print("近 24 小时没有可读的巡航记录。启动检查提前失败也可能出现这种情况。")
        if report["log"]["state"] != "read":
            print("未读取到启动日志。若启动失败，请将诊断工具放到正在使用的 MSAP.exe 旁再运行。")
        try:
            path = export(report, root)
        except OSError:
            path = export(report, Path.home())
        print("已保存本次诊断，请提供这个文件")
        print(path)
        return 0
    except Exception as exc:
        print("未能生成报告。请核对运行账号和目录读写权限。", type(exc).__name__)
        return 1
    finally:
        if sys.stdin and sys.stdin.isatty() and "--no-pause" not in sys.argv:
            try:
                input("按回车关闭。")
            except EOFError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
