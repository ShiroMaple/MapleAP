"""Run independent, local pixel fixtures against a saved behavioral baseline."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from src.version import __version__
from .compare import compare, pixel_changed


_ID = re.compile(r"[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_-]{0,47}")
_OPTIONS = {"id", "directory", "samples_root", "limit", "published_only"}


def _cases(path):
    source = json.loads(path.read_bytes())
    if (not isinstance(source, dict) or set(source) != {"format", "cases"}
            or type(source["format"]) is not int or source["format"] != 1
            or not isinstance(source["cases"], list) or not source["cases"]):
        raise ValueError("Expected a format 1 manifest with a nonempty cases array")
    seen = set()
    result = []
    for case in source["cases"]:
        if not isinstance(case, dict) or set(case) - _OPTIONS:
            raise ValueError("Invalid case or unknown option")
        name = case.get("id")
        if not isinstance(name, str) or not _ID.fullmatch(name) or name.casefold() in seen:
            raise ValueError("Invalid or duplicate case id")
        seen.add(name.casefold())
        args = []
        for key in ("directory", "samples_root"):
            if key == "samples_root" and key not in case:
                continue
            value = case.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} needs a valid {key}")
            directory = (path.parent / value).resolve(strict=True)
            if not directory.is_dir():
                raise ValueError(f"{name} requires a directory for {key}")
            if key == "samples_root":
                args.append("--samples-root")
            args.append(str(directory))
        if "limit" in case:
            if type(case["limit"]) is not int or case["limit"] <= 0:
                raise ValueError(f"{name} has an invalid frame limit")
            args.extend(("--limit", str(case["limit"])))
        if type(case.get("published_only", False)) is not bool:
            raise ValueError(f"{name} needs a boolean published_only")
        if case.get("published_only"):
            args.append("--published-only")
        result.append((name, args))
    return result


def _file(directory, name):
    return directory / f"case-{name}.json"


def _baseline(directory, cases):
    index = json.loads((directory / "suite.json").read_bytes())
    if (not isinstance(index, dict) or index.get("format") != 1 or index.get("kind") != "pixel_suite"
            or not isinstance(index.get("cases"), list) or index.get("failed") != 0):
        raise ValueError("Incomplete or invalid baseline suite")
    saved = {item["id"]: item["sha256"] for item in index["cases"]}
    if len(saved) != len(index["cases"]) or set(saved) != {name for name, _ in cases}:
        raise ValueError("The baseline and candidate must contain the same cases")
    for name, _ in cases:
        path = _file(directory, name)
        if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != saved[name]:
            raise ValueError(f"Missing or modified baseline for {name}")


def _recompute(args, output):
    # A fresh process isolates profile selection, templates and planner caches.
    # Only explicit pixel arguments are accepted, never a command from the file.
    subprocess.run([sys.executable, "-m", "tools.replay_patrol", "pixels", *args, "--out", str(output)],
                   cwd=Path(__file__).resolve().parents[2], check=True,
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


def run_suite(manifest, output, *, baseline=None):
    """No game, desktop or controller. Only the local manifest contains paths."""
    cases = _cases(manifest)
    if baseline is not None:
        _baseline(baseline, cases)
    output = output.resolve()
    output.mkdir(exist_ok=False)
    results = []
    for name, args in cases:
        path = _file(output, name)
        entry = {"id": name}
        try:
            _recompute(args, path)
            data = path.read_bytes()
            report = json.loads(data)
            if report.get("kind") != "pixels" or report.get("execute") is not False or not report["frames"]:
                raise ValueError("Invalid pixel result")
            entry.update(sha256=sha256(data).hexdigest(), frames=report["frames"],
                         profile=report["profile"], cadence=report["cadence"],
                         decision_work_ms=report["performance"]["decision_work_ms"])
            if baseline is not None:
                diff = compare(_file(baseline, name), path)
                entry["comparison"] = diff
                entry["status"] = "changed" if pixel_changed(diff) else "identical"
            else:
                entry["status"] = "recorded"
        except (subprocess.CalledProcessError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            # Continue independent cases, and never accept this suite as a baseline.
            entry.update(status="failed", error=type(exc).__name__)
            print(f"Replay case {name} failed ({type(exc).__name__})", file=sys.stderr)
        results.append(entry)
    report = dict(format=1, kind="pixel_suite", replay_version=__version__, cases=results,
                  failed=sum(r["status"] == "failed" for r in results),
                  changed=sum(r["status"] == "changed" for r in results))
    with (output / "suite.json").open("x", encoding="utf8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report
