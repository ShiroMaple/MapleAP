"""Offline tests for tools.patrol_worker transport protocol and observer behavior."""
from __future__ import annotations

import ast
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time

import cv2
import numpy as np

from tools import patrol_worker as pw

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._lock = threading.Lock()
        self._now = start

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _run_worker_subprocess(
    body: str,
    stdin_data: bytes,
    *,
    close_stdin: bool = False,
    extra_args: tuple[str, ...] = ("--flag", "x"),
) -> subprocess.CompletedProcess[bytes]:
    indented_body = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    script = (
        "import sys, types\n"
        "from tools import patrol_worker\n"
        "mod = types.ModuleType('tools.trial_v15')\n"
        "def fake_main(*, observer=None):\n"
        "    assert observer is not None\n"
        f"{indented_body}\n"
        "mod.main = fake_main\n"
        "sys.modules['tools.trial_v15'] = mod\n"
        f"sys.argv = ['tools.patrol_worker', *{list(extra_args)!r}]\n"
        "raise SystemExit(patrol_worker.main())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=REPO_ROOT,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    chunks: dict[str, list[bytes]] = {"out": [], "err": []}

    def _drain(stream, key: str) -> None:
        chunks[key].append(stream.read())

    t_out = threading.Thread(target=_drain, args=(proc.stdout, "out"), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, "err"), daemon=True)
    t_out.start()
    t_err.start()
    try:
        if stdin_data:
            proc.stdin.write(stdin_data)
            proc.stdin.flush()
        if close_stdin:
            proc.stdin.close()
        returncode = proc.wait(timeout=10)
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        proc.stdout.close()
        proc.stderr.close()
    return subprocess.CompletedProcess(proc.args, returncode, b"".join(chunks["out"]), b"".join(chunks["err"]))


def _parse_json_lines(raw: bytes) -> list[dict]:
    lines = raw.decode("utf-8").splitlines()
    parsed = [json.loads(line) for line in lines]
    assert all(isinstance(item, dict) and isinstance(item.get("kind"), str) for item in parsed)
    return parsed


def test_lifecycle_stdout_isolation_and_argv_preserved():
    body = """
    print("runner stdout noise")
    print("runner argv:", sys.argv[1:])
    observer.event("bounds", left=10, right=90)
    observer.event("warmup", frames=3)
    observer.event("running", start=1.5, seconds=30)
    observer.decision({"frame": 1, "action": "attack", "hp": 88.5, "secret": "drop"}, frame=None)
    observer.executed({"frame": 1, "action": "attack", "sent": "attack", "jump_press_time": 1.0, "attack_press_time": 1.2})
    observer.event("stopping", reason="deadline")
    observer.event("final", reason="deadline", hide={"confirmed": True}, elapsed=30.0)
    """
    proc = _run_worker_subprocess(
        body,
        b"ping\n",
        extra_args=("--profile", "mscw_classic", "--read-only"),
    )
    assert proc.returncode == 0
    assert b"Fatal Python error" not in proc.stderr
    assert b"runner stdout noise" in proc.stderr
    assert b"['--profile', 'mscw_classic', '--read-only']" in proc.stderr
    assert b"runner stdout noise" not in proc.stdout

    msgs = _parse_json_lines(proc.stdout)
    kinds = [m["kind"] for m in msgs]
    lifecycle = [k for k in kinds if k in ("bounds", "warmup", "running", "stopping", "final")]
    assert lifecycle == ["bounds", "warmup", "running", "stopping", "final"]
    assert "decision" in kinds and "execution" in kinds
    running = next(m for m in msgs if m["kind"] == "running")
    final = next(m for m in msgs if m["kind"] == "final")
    assert running == {"kind": "running", "start": 1.5, "seconds": 30}
    assert final == {"kind": "final", "reason": "deadline", "hide": {"confirmed": True}, "elapsed": 30.0}
    decision = next(m for m in msgs if m["kind"] == "decision")
    execution = next(m for m in msgs if m["kind"] == "execution")
    assert decision["row"] == {"frame": 1, "action": "attack", "hp": 88.5}
    assert execution["row"] == {
        "frame": 1,
        "action": "attack",
        "sent": "attack",
        "jump_press_time": 1.0,
        "attack_press_time": 1.2,
    }


def test_error_on_exception_and_nonzero_system_exit():
    proc_exc = _run_worker_subprocess("raise RuntimeError('boom')", b"ping\n")
    assert proc_exc.returncode == 1
    msgs_exc = _parse_json_lines(proc_exc.stdout)
    assert msgs_exc[-1]["kind"] == "error"
    assert "RuntimeError: boom" in msgs_exc[-1]["message"]

    proc_exit = _run_worker_subprocess("raise SystemExit('bad config')", b"ping\n")
    assert proc_exit.returncode == 1
    msgs_exit = _parse_json_lines(proc_exit.stdout)
    assert msgs_exit[-1]["kind"] == "error"
    assert msgs_exit[-1]["message"] == "bad config"

    proc_code = _run_worker_subprocess("raise SystemExit(2)", b"ping\n")
    assert proc_code.returncode == 2
    msgs_code = _parse_json_lines(proc_code.stdout)
    assert msgs_code[-1]["kind"] == "error"
    assert msgs_code[-1]["code"] == 2
    assert msgs_code[-1]["message"]

    proc_bool = _run_worker_subprocess("raise SystemExit(True)", b"ping\n")
    assert proc_bool.returncode == 1
    msgs_bool = _parse_json_lines(proc_bool.stdout)
    assert msgs_bool[-1]["kind"] == "error"
    assert msgs_bool[-1]["code"] == 1

    proc_ok = _run_worker_subprocess("raise SystemExit(0)", b"ping\n")
    assert proc_ok.returncode == 0
    assert _parse_json_lines(proc_ok.stdout) == []


def test_requires_first_ping_before_running_runner():
    proc_eof = _run_worker_subprocess("observer.event('running', start=0, seconds=10)", b"", close_stdin=True)
    assert proc_eof.returncode == 1
    msgs_eof = _parse_json_lines(proc_eof.stdout)
    assert [m["kind"] for m in msgs_eof] == ["error"]

    proc_pause = _run_worker_subprocess("observer.event('running', start=0, seconds=10)", b"pause\nping\n")
    assert proc_pause.returncode == 1
    msgs_pause = _parse_json_lines(proc_pause.stdout)
    assert [m["kind"] for m in msgs_pause] == ["error"]
    assert msgs_pause[0]["reason"] == "paused"

    obs = pw.PatrolObserver(heartbeat_timeout=0.05)
    obs.start()
    try:
        assert not obs.wait_for_ping()
        assert obs.stop_reason() == "interlock"
    finally:
        obs.close()


def test_live_settings_replace_queued_values_and_preserve_guards():
    from types import SimpleNamespace
    from tools.patrol_worker import PatrolObserver
    from tools.trial_context import observer_stop

    obs = PatrolObserver()
    cmd = b'settings {"hp_pct":65,"mp_pct":40,"one_shot":true,"skip_aligned_turn":false}'
    assert obs._handle_line(cmd) and obs._handle_line(cmd.replace(b"65", b"69"))
    settings = obs.take_settings()
    assert obs.take_settings() is None and obs.stop_reason() is None
    guard = SimpleNamespace(hp_stop_pct=25, next_hp_at=123)
    battle = SimpleNamespace(allow_prediction=True)
    executor = SimpleNamespace()
    settings.apply(SimpleNamespace(supply_guard=guard, local_battle=battle), executor)
    assert guard.hp_stop_pct == 25 and guard.next_hp_at == 123
    assert (guard.hp_heal_pct, guard.mp_heal_pct) == (69, 40)
    assert battle.one_shot and not executor.skip_aligned_turn
    assert obs._handle_line(cmd)
    for control in (b"pause", b"global_stop", b"pause"):
        obs._handle_line(control)
    assert observer_stop(obs) == "global_stop" and obs.take_settings() is None
    obs._handle_line(b"takeover")
    obs._handle_line(b"global_stop")
    assert observer_stop(obs) == "human_required"
    for bad in (cmd.replace(b"65", b"101"), cmd.replace(b"true", b"1"),
                cmd.replace(b"}", b',"execute":true}'), cmd.replace(b"hp_pct", b"hp_stop_pct")):
        obs = PatrolObserver()
        assert not obs._handle_line(bad) and observer_stop(obs) == "interlock"


def test_pause_takeover_priority_and_no_resume():
    in_r, in_w = os.pipe()
    events: list[dict] = []
    obs = pw.PatrolObserver(in_fd=in_r, emit=events.append, heartbeat_timeout=3.0)
    obs.start()
    try:
        os.write(in_w, b"pi")
        os.write(in_w, b"ng\n")
        assert obs.wait_for_ping(timeout=1.0)
        assert obs.stop_reason() is None

        os.write(in_w, b"pause\n")
        assert _wait_until(lambda: obs.stop_reason() == "paused")
        os.write(in_w, b"ping\n")
        time.sleep(0.05)
        assert obs.stop_reason() == "paused"

        os.write(in_w, b"takeover\n")
        assert _wait_until(lambda: obs.stop_reason() == "human_required")
        os.write(in_w, b"pause\nclose\nping\n")
        os.close(in_w)
        in_w = -1
        time.sleep(0.05)
        assert obs.stop_reason() == "human_required"
    finally:
        if in_w >= 0:
            os.close(in_w)
        obs.close()
        os.close(in_r)


def test_heartbeat_timeout_close_eof_and_malformed_interlock():
    clock = _FakeClock()
    in_r, in_w = os.pipe()
    obs = pw.PatrolObserver(in_fd=in_r, clock=clock, heartbeat_timeout=3.0)
    obs.start()
    try:
        os.write(in_w, b"ping\n")
        assert obs.wait_for_ping(timeout=1.0)
        clock.advance(2.9)
        assert obs.stop_reason() is None
        clock.advance(0.2)
        assert obs.stop_reason() == "interlock"
        os.write(in_w, b"ping\npause\n")
        time.sleep(0.05)
        assert obs.stop_reason() == "interlock"
        os.write(in_w, b"takeover\n")
        assert _wait_until(lambda: obs.stop_reason() == "human_required")
    finally:
        os.close(in_w)
        obs.close()
        os.close(in_r)

    in_r, in_w = os.pipe()
    obs = pw.PatrolObserver(in_fd=in_r)
    obs.start()
    try:
        os.write(in_w, b"ping\nclose\n")
        assert _wait_until(lambda: obs.stop_reason() == "interlock")
    finally:
        os.close(in_w)
        obs.close()
        os.close(in_r)

    in_r, in_w = os.pipe()
    obs = pw.PatrolObserver(in_fd=in_r)
    obs.start()
    try:
        os.write(in_w, b"ping\n")
        assert obs.wait_for_ping(timeout=1.0)
        os.close(in_w)
        in_w = -1
        assert _wait_until(lambda: obs.stop_reason() == "interlock")
    finally:
        if in_w >= 0:
            os.close(in_w)
        obs.close()
        os.close(in_r)

    in_r, in_w = os.pipe()
    obs = pw.PatrolObserver(in_fd=in_r)
    obs.start()
    try:
        os.write(in_w, b"ping\n\xff\xfe\n")
        assert _wait_until(lambda: obs.stop_reason() == "interlock")
    finally:
        os.close(in_w)
        obs.close()
        os.close(in_r)


def test_broken_stdout_pipe_latches_interlock():
    out_r, out_w = os.pipe()
    os.close(out_r)
    obs = pw.PatrolObserver(out_fd=out_w)
    obs.start()
    try:
        obs.event("running", start=1.0, seconds=10)
        assert _wait_until(lambda: obs.stop_reason() == "interlock")
    finally:
        obs.close()
        os.close(out_w)


def test_json_filtering_and_no_qt_import():
    tree = ast.parse(Path(pw.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(name.startswith(("PyQt", "PySide", "qtpy")) for name in imported)

    qt_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tools.patrol_worker; "
            "assert not any(m.startswith(('PyQt', 'PySide')) for m in sys.modules)",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=10,
    )
    assert qt_check.returncode == 0, qt_check.stderr.decode("utf-8", "replace")

    raw_row = {
        "frame": np.int64(12),
        "action": "attack",
        "reason": "close_throw",
        "phase": "engage",
        "side": "right",
        "stationary": True,
        "throw_mode": "low",
        "close_throw": {"ok": True, "bad": float("inf")},
        "travel": "none",
        "supply": {"hp_pot": True, "img": np.zeros((4, 4, 3), dtype=np.uint8)},
        "target_species": "snail",
        "hp": float("nan"),
        "mp": np.float32(55.5),
        "position": (120.0, float("inf")),
        "attack_mode": "jump+a",
        "paired_phase": "lower",
        "stationary_loot": {"stage": "approach", "drop_x": 100, "extra": b"raw"},
        "inference": {"evidence": {"direct": 1, "bad": object()}, "tracks": [{"x": 1}]},
        "sent": "attack",
        "jump_press_time": 10.2,
        "attack_press_time": 10.35,
        "detections": [{"box": [1, 2, 3, 4]}],
        "frame_image": np.zeros((10, 10, 3), dtype=np.uint8),
        "raw_blob": b"\x00\x01",
    }

    dec = pw.filter_row(raw_row, execution=False)
    exe = pw.filter_row(raw_row, execution=True)
    assert dec is not None and exe is not None
    assert "sent" not in dec and "jump_press_time" not in dec and "attack_press_time" not in dec
    assert exe["sent"] == "attack" and exe["jump_press_time"] == 10.2 and exe["attack_press_time"] == 10.35
    for out in (dec, exe):
        assert out["frame"] == 12
        assert "hp" not in out
        assert "position" not in out
        assert out["close_throw"] == {"ok": True}
        assert out["supply"] == {"hp_pot": True}
        assert out["stationary_loot"] == {"stage": "approach"}
        assert out["evidence"] == {"direct": 1}
        assert "detections" not in out and "frame_image" not in out and "raw_blob" not in out
        assert "inference" not in out
        json.dumps(out, allow_nan=False)

    assert pw.filter_row({"position": (120.0, 340.0)}) == {"position": [120.0, 340.0]}
    assert pw.filter_row({"stationary_loot": {"drop_x": 100}}) == {}
    assert pw.filter_row({"stationary_loot": "approach"}) == {}
    assert pw.filter_row({"inference": {"tracks": []}}) == {}


def test_feedback_mutation_safety_preview_resize_and_throttle():
    emitted: list[dict] = []
    obs = pw.PatrolObserver(
        emit=emitted.append,
        preview_max_edge=900,
        preview_interval=0.2,
        preview_quality=75,
    )
    obs.start()
    big_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    big_frame[100:200, 300:400] = (0, 200, 255)
    try:
        row = {"frame": 1, "action": "attack", "hp": 90}
        obs.decision(row, big_frame)
        row["action"] = "mutated"
        obs.executed({"frame": 1, "action": "attack", "sent": "attack", "jump_press_time": 1.1, "attack_press_time": 1.2})
        assert _wait_until(
            lambda: {m["kind"] for m in emitted} >= {"decision", "execution", "preview"},
            timeout=2.0,
        )
    finally:
        obs.close()

    decision = next(m for m in emitted if m["kind"] == "decision")
    execution = next(m for m in emitted if m["kind"] == "execution")
    preview = next(m for m in emitted if m["kind"] == "preview")
    assert decision["row"] == {"frame": 1, "action": "attack", "hp": 90}
    assert execution["row"]["sent"] == "attack"
    assert execution["row"]["jump_press_time"] == 1.1
    assert execution["row"]["attack_press_time"] == 1.2
    raw_jpg = base64.b64decode(preview["jpeg"])
    decoded = cv2.imdecode(np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[1] == 900 and decoded.shape[0] == 506

    # Small frames are not upscaled.
    small = np.zeros((300, 400, 3), dtype=np.uint8)
    small_b64 = pw.encode_preview(small, max_edge=900)
    assert small_b64 is not None
    small_img = cv2.imdecode(np.frombuffer(base64.b64decode(small_b64), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert small_img.shape[:2] == (300, 400)

    # Preview emissions stay throttled at <= 5 Hz under rapid bursts.
    encode_times: list[float] = []
    throttled: list[dict] = []

    def _stub_encode(_frame) -> str:
        encode_times.append(time.monotonic())
        return "stub"

    obs2 = pw.PatrolObserver(
        emit=throttled.append,
        preview_interval=0.2,
        encoder=_stub_encode,
    )
    obs2.start()
    try:
        end = time.monotonic() + 0.45
        idx = 0
        while time.monotonic() < end:
            idx += 1
            obs2.decision({"frame": idx, "action": "wait"}, big_frame)
            time.sleep(0.02)
        assert _wait_until(lambda: len(encode_times) >= 2, timeout=2.0)
    finally:
        obs2.close()
    assert len(encode_times) >= 2
    assert all(b - a >= 0.2 for a, b in zip(encode_times, encode_times[1:]))


def test_critical_events_preserved_under_event_flood():
    emitted: list[dict] = []
    obs = pw.PatrolObserver(emit=emitted.append)
    obs.start()
    try:
        for i in range(pw.MAX_EVENTS + 50):
            obs.event("notice", i=i)
        obs.event("recording_error", reason="recording_failed")
        obs.event("human_required", message="takeover")
        obs.event("final", reason="human_required", hide={"skipped": True}, elapsed=1.0)
        obs.event("error", message="after")
    finally:
        obs.close()
    kinds = {m["kind"] for m in emitted}
    assert {"human_required", "final", "error", "recording_error"}.issubset(kinds)
