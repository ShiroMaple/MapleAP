"""OpenSSH ForceCommand target. Stdio only. No network listener or shell commands."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import anyio

from src.telemetry.reader import Monitor
from src.telemetry import storage
from tools.mapleap_diagnose import metadata
from tools.mapleap_mcp import serve


def _local_path(value):
    if not isinstance(value, str):
        return None
    path = Path(value)
    if (not path.is_absolute() or ".." in path.parts or value.startswith(("//", "\\"))
            or (os.name == "nt" and (len(path.drive) != 2 or path.drive[1] != ":"))):
        return None
    return path


def _paths(install):
    """Only read fixed paths installed by the administrator, never client-supplied paths."""
    root = install
    custom = None
    try:
        with (install / "source.json").open("rb") as stream:
            raw = stream.read(8193)
        info = json.loads(raw.decode("utf-8-sig")) if len(raw) <= 8192 else {}
        if isinstance(info, dict) and info.get("schema") == 1:
            root = _local_path(info.get("root")) or root
            custom = _local_path(info.get("observations"))
    except (OSError, ValueError, RecursionError):
        pass
    return custom or storage.observation_dir(), root


class SSHMonitor(Monitor):
    def __init__(self, directory, root):
        super().__init__(directory)
        self.root = root

    def get_status(self, run_id=None):
        result = super().get_status(run_id)
        if run_id is None:
            # Recheck when discovering a run. A long-lived client can see a new failure.
            result = dict(result, diagnostic=metadata(self.directory, self.root))
        return result


def main():
    install = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    try:
        directory, root = _paths(install)
        anyio.run(serve, SSHMonitor(directory, root))
    except KeyboardInterrupt:
        return 0
    except Exception:
        print("MapleAP observer unavailable.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
