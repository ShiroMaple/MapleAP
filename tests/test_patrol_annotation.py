"""Offline tests for tools.patrol_annotation and patrol_worker --annotate-only."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
import types
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import yaml

from src.core.config import config
from src.core.context import context
from src.decision import patrol_bounds as pb
from src.decision.patrol_bounds import Bounds, MiniSample, save_bounds
from src.decision.v09 import NameplateUnavailable
from tools import paired_editor, paired_setup, patrol_annotation as pa, patrol_bounds_editor

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_SAME_ARGS = [
    "--profile", "mscw_classic",
    "--job", "assassin",
    "--character", "assassin_main",
    "--floor-strategy", "same",
]
VALID_PAIRED_ARGS = [
    "--profile", "mscw_classic",
    "--job", "assassin",
    "--character", "assassin_main",
    "--floor-strategy", "paired",
]


class _FakeObserver:
    def __init__(self, reason: str | None = None) -> None:
        self._lock = threading.Lock()
        self._reason = reason
        self._raise: Exception | None = None
        self.events: list[tuple[str, dict]] = []

    def stop_reason(self) -> str | None:
        with self._lock:
            if self._raise is not None:
                raise self._raise
            return self._reason

    def set_reason(self, reason: str | None) -> None:
        with self._lock:
            self._reason = reason

    def set_raise(self, exc: Exception) -> None:
        with self._lock:
            self._raise = exc

    def event(self, kind: str, **payload) -> None:
        with self._lock:
            self.events.append((kind, copy.deepcopy(payload)))


class _FakeCapturer:
    def __init__(self, *, window: int | None = 42, frame=None, after_hwnd: int | None = None) -> None:
        self._window = window
        self._frame = frame
        self._after_hwnd = window if after_hwnd is None else after_hwnd
        self.hwnd: int | None = None
        self.grab_calls = 0

    def find_window(self) -> int | None:
        return self._window

    def grab_frame(self):
        self.grab_calls += 1
        self.hwnd = self._after_hwnd
        return self._frame

    def focus_window(self, hwnd: int) -> bool:
        raise AssertionError(f"focus_window must never be called in annotation mode ({hwnd})")


class _FakeHandler:
    def __init__(self) -> None:
        self.responses: list[tuple[int, dict]] = []

    def _send_json(self, status: int, payload: dict) -> None:
        self.responses.append((status, copy.deepcopy(dict(payload))))


def _expected_frame_size() -> tuple[int, int]:
    profile = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    return int(w), int(h)


def _sample(xy: tuple[float, float] = (50.0, 60.0)) -> MiniSample:
    crop = np.full((120, 140, 3), 64, dtype=np.uint8)
    sig = np.linspace(1.0, 2.0, 16 * 12, dtype=np.float32).reshape(12, 16)
    return MiniSample(crop=crop, xy=xy, signature=sig)


def _install_fake_capture(monkeypatch, capturer: _FakeCapturer, *, screen_access: bool = True) -> None:
    # This fixture supplies Quartz and a fake MacOSCapturer, even on Windows.
    monkeypatch.setattr("tools.patrol_platform.is_windows", lambda: False)
    quartz = types.ModuleType("Quartz")
    quartz.CGPreflightScreenCaptureAccess = lambda: screen_access
    quartz.CGPreflightPostEventAccess = lambda: (_ for _ in ()).throw(
        AssertionError("PostEvent permission must not be checked during read-only annotation")
    )
    cap_mod = types.ModuleType("src.capture.macos")
    cap_mod.MacOSCapturer = lambda: capturer
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "src.capture.macos", cap_mod)


def _install_fake_minimap(monkeypatch, sample: MiniSample | None) -> None:
    class _FakeReader:
        def __init__(self, profile_name: str) -> None:
            self.profile_name = profile_name

        def read(self, frame):
            return sample

        def same_map(self, a, b) -> bool:
            return (
                a.crop.shape[:2] == b.crop.shape[:2]
                and a.signature.shape == b.signature.shape
                and np.allclose(a.signature, b.signature)
            )

    monkeypatch.setattr(pb, "MinimapReader", _FakeReader)
    # PairedSetup keeps its own import, even if another test loaded it first.
    monkeypatch.setattr(paired_setup, "MinimapReader", _FakeReader)


def _drive_session(monkeypatch, module, session_cls_name: str, action, *, observer: _FakeObserver | None = None):
    """Capture the live loopback editor session without launching a browser or socket client."""
    real_cls = getattr(module, session_cls_name)
    state: dict = {"session": None, "url": None, "errors": [], "threads": []}

    class _CapturingSession(real_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state["session"] = self

    def _open(url: str, new: int = 0) -> bool:
        state["url"] = url
        parsed = urlsplit(url)
        assert parsed.hostname == "127.0.0.1"
        assert parsed.port and parsed.port > 0
        assert parse_qs(parsed.query).get("token", [""])[0] == state["session"].token

        def _run() -> None:
            try:
                action(state["session"])
            except BaseException as exc:  # pragma: no cover - surfaced in caller
                state["errors"].append(exc)
                if observer is not None:
                    observer.set_reason("interlock")

        t = threading.Thread(target=_run, daemon=True)
        state["threads"].append(t)
        t.start()
        return True

    monkeypatch.setattr(module, session_cls_name, _CapturingSession)
    monkeypatch.setattr(module.webbrowser, "open", _open)
    return state


def _join_and_assert_closed(state: dict) -> None:
    for t in state["threads"]:
        t.join(timeout=2)
    if state["errors"]:
        raise state["errors"][0]
    session = state["session"]
    assert session is not None
    assert session._server is None
    assert session._thread is None


def _run_worker_subprocess(
    body: str,
    stdin_data: bytes,
    *,
    extra_args: tuple[str, ...],
    close_stdin: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    indented = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    script = (
        "import sys, types\n"
        "from tools import patrol_worker\n"
        "trial_mod = types.ModuleType('tools.trial_v15')\n"
        "def fake_trial_main(*, observer=None):\n"
        "    print('ROUTE:trial_v15', file=sys.stderr, flush=True)\n"
        "    observer.event('trial_called')\n"
        "trial_mod.main = fake_trial_main\n"
        "sys.modules['tools.trial_v15'] = trial_mod\n"
        "ann_mod = types.ModuleType('tools.patrol_annotation')\n"
        "def fake_annotate(argv, *, observer=None):\n"
        f"{indented}\n"
        "ann_mod.annotate = fake_annotate\n"
        "sys.modules['tools.patrol_annotation'] = ann_mod\n"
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
    chunks = {"out": [], "err": []}
    t_out = threading.Thread(target=lambda: chunks["out"].append(proc.stdout.read()), daemon=True)
    t_err = threading.Thread(target=lambda: chunks["err"].append(proc.stderr.read()), daemon=True)
    t_out.start()
    t_err.start()
    try:
        if stdin_data:
            proc.stdin.write(stdin_data)
            proc.stdin.flush()
        if close_stdin:
            proc.stdin.close()
        rc = proc.wait(timeout=10)
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        proc.stdout.close()
        proc.stderr.close()
    return subprocess.CompletedProcess(proc.args, rc, b"".join(chunks["out"]), b"".join(chunks["err"]))


def _parse_jsonl(raw: bytes) -> list[dict]:
    items = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert all(isinstance(i, dict) and isinstance(i.get("kind"), str) for i in items)
    return items


# ---- parse_args strict validation ----

def test_parse_args_accepts_same_and_paired_in_any_order():
    a = pa.parse_args(VALID_SAME_ARGS)
    assert a == pa.AnnotationArgs("mscw_classic", "assassin", "assassin_main", "same")
    b = pa.parse_args([
        "--floor-strategy", "paired",
        "--character", "assassin_main",
        "--job", "assassin",
        "--profile", "mscw_classic",
    ])
    assert b == pa.AnnotationArgs("mscw_classic", "assassin", "assassin_main", "paired")


@pytest.mark.parametrize("bad_argv", [
    [],
    VALID_SAME_ARGS[:-2],
    [*VALID_SAME_ARGS, "--execute"],
    [*VALID_SAME_ARGS, "--read-only"],
    [*VALID_SAME_ARGS, "--edit-bounds"],
    [*VALID_SAME_ARGS, "--seconds", "30"],
    [*VALID_SAME_ARGS, "--output", "tmp"],
    [*VALID_SAME_ARGS, "--annotate-only"],
    ["--profile=mscw_classic", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "same"],
    ["--profile", "mscw_classic", "--job", "assassin", "--job", "assassin", "--floor-strategy", "same"],
    ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "auto"],
    ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "stationary"],
    ["--profile", "", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "same"],
    ["--profile", "-mscw", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "same"],
    ["--help"],
])
def test_parse_args_rejects_invalid_and_extra_flags(bad_argv):
    with pytest.raises(ValueError):
        pa.parse_args(bad_argv)


# ---- patrol_worker routing & transport ----

def test_worker_routes_exact_annotate_only_and_never_enters_trial():
    body = """
    print("annotation stdout noise")
    assert argv == ['--profile', 'mscw_classic', '--job', 'assassin', '--character', 'assassin_main', '--floor-strategy', 'same']
    observer.event("annotating")
    observer.event("annotation_saved", mode="same", bounds={"left": 20.0, "right": 100.0, "y": 60.0, "tolerance": 2.0})
    """
    proc = _run_worker_subprocess(body, b"ping\n", extra_args=("--annotate-only", *VALID_SAME_ARGS))
    assert proc.returncode == 0
    assert b"annotation stdout noise" in proc.stderr
    assert b"ROUTE:trial_v15" not in proc.stderr
    events = _parse_jsonl(proc.stdout)
    assert [e["kind"] for e in events] == ["annotating", "annotation_saved"]
    assert events[1]["mode"] == "same"
    assert events[1]["bounds"]["left"] == 20.0


@pytest.mark.parametrize("extra_args", [
    ("--annotate-only=1", *VALID_SAME_ARGS),
    (*VALID_SAME_ARGS, "--annotate-only"),
])
def test_worker_non_exact_argv1_stays_on_trial_route(extra_args):
    body = "raise AssertionError('annotate should not be called')"
    proc = _run_worker_subprocess(body, b"ping\n", extra_args=extra_args)
    assert proc.returncode == 0
    assert b"ROUTE:trial_v15" in proc.stderr
    assert [e["kind"] for e in _parse_jsonl(proc.stdout)] == ["trial_called"]


def test_worker_annotate_requires_initial_ping_and_reports_errors_without_final():
    no_ping = _run_worker_subprocess(
        "raise AssertionError('must not run without ping')",
        b"close\n",
        extra_args=("--annotate-only", *VALID_SAME_ARGS),
        close_stdin=True,
    )
    assert no_ping.returncode == 1
    events = _parse_jsonl(no_ping.stdout)
    assert [e["kind"] for e in events] == ["error"]
    assert events[0]["reason"] == "interlock"

    failed = _run_worker_subprocess(
        "raise RuntimeError('巡航边界编辑器已关闭，未保存')",
        b"ping\n",
        extra_args=("--annotate-only", *VALID_SAME_ARGS),
    )
    assert failed.returncode == 1
    err_events = _parse_jsonl(failed.stdout)
    assert [e["kind"] for e in err_events] == ["error"]
    assert "巡航边界编辑器已关闭，未保存" in err_events[0]["message"]


def test_worker_rejects_execute_flag_before_capture_or_config():
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "tools.patrol_worker", "--annotate-only", *VALID_SAME_ARGS, "--execute"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=REPO_ROOT,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        proc.stdin.write(b"ping\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=10)
        out = proc.stdout.read()
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
    assert rc == 1
    events = _parse_jsonl(out)
    assert [e["kind"] for e in events] == ["error"]
    assert "参数错误" in events[0]["message"]


# ---- loadout, unsupported jobs, and read-only isolation ----

def test_unsupported_job_and_missing_paired_capability_rejected(monkeypatch):
    from src.decision import loadout as loadout_mod
    real_resolve = loadout_mod.resolve

    def _missing_capability(profile, job=None, character=None, *, execute=False, **kwargs):
        assert execute is False
        res = real_resolve(profile, job, character, execute=False, **kwargs)
        skill = res["loadout"]["job"]
        if job == "magician":
            # Magicians inherit movement settings. Simulate an unsupported job after resolution.
            assert skill["patrol_bounds"]["enabled"]
            skill.pop("patrol_bounds")
        else:
            skill["patrol_bounds"].pop("paired_knot_score")
        return res

    obs = _FakeObserver()
    monkeypatch.setattr(loadout_mod, "resolve", _missing_capability)
    monkeypatch.setattr(pa, "_capture_once", lambda *a, **kw: pytest.fail("Unexpected screen capture"))
    with pytest.raises(ValueError, match="未开放巡航范围标注"):
        pa.annotate(
            ["--profile", "mscw_classic", "--job", "magician", "--character", "shiftgolf", "--floor-strategy", "same"],
            observer=obs,
        )
    assert obs.events == []

    with pytest.raises(ValueError, match="双层巡航"):
        pa.annotate(VALID_PAIRED_ARGS, observer=obs)
    assert obs.events == []


def test_profile_not_persisted_and_resolve_execute_false(monkeypatch, tmp_path):
    orig_user_path = config.user_path
    orig_cfg = copy.deepcopy(config._config)
    switch_calls: list[tuple[str, bool]] = []
    real_switch = config.switch_profile

    def _spy_switch(name: str, persist: bool = True) -> bool:
        switch_calls.append((name, persist))
        return real_switch(name, persist=persist)

    monkeypatch.setattr(config, "switch_profile", _spy_switch)
    from src.decision import loadout as loadout_mod
    real_resolve = loadout_mod.resolve
    resolve_flags: list[bool] = []

    def _spy_resolve(profile, job=None, character=None, *, execute=False, **kwargs):
        resolve_flags.append(execute)
        res = real_resolve(profile, job, character, execute=execute, **kwargs)
        res["loadout"]["job"]["patrol_bounds"]["enabled"] = False
        return res

    monkeypatch.setattr(loadout_mod, "resolve", _spy_resolve)
    with pytest.raises(ValueError, match="未开放巡航范围标注"):
        pa.annotate(VALID_SAME_ARGS, observer=_FakeObserver())

    assert switch_calls == [("mscw_classic", False)]
    assert resolve_flags == [False]
    assert config.user_path == orig_user_path
    assert config._config == orig_cfg
    assert not list(tmp_path.iterdir())


def test_annotation_module_does_not_import_trial_or_input():
    import ast
    src = (REPO_ROOT / "tools/patrol_annotation.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = set()
    attrs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
            imports.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Attribute):
            attrs.add(node.attr)
    for forbidden in ("tools.trial_v15", "tools.trial_v111", "src.input", "src.input.macos"):
        assert not any(mod == forbidden or mod.startswith(forbidden + ".") for mod in imports), forbidden
    assert "focus_window" not in attrs
    assert "CGPreflightPostEventAccess" not in attrs


# ---- single capture validation ----

@pytest.mark.parametrize("screen_access,is_running,window,frame,after_hwnd,match", [
    (False, False, 42, np.zeros((10, 10, 3), dtype=np.uint8), 42, "屏幕录制权限"),
    (True, True, 42, np.zeros((10, 10, 3), dtype=np.uint8), 42, "运行中的控制器"),
    (True, False, None, np.zeros((10, 10, 3), dtype=np.uint8), None, "唯一可见"),
    (True, False, 42, None, 42, "采集失败"),
    (True, False, 42, np.zeros((10, 10, 3), dtype=np.uint8), 99, "窗口已变化"),
    (True, False, 42, np.zeros((100, 100, 3), dtype=np.uint8), 42, "窗口尺寸为 100×100"),
])
def test_capture_guards_reject_before_annotating(monkeypatch, screen_access, is_running, window, frame, after_hwnd, match):
    cap = _FakeCapturer(window=window, frame=frame, after_hwnd=after_hwnd)
    _install_fake_capture(monkeypatch, cap, screen_access=screen_access)
    monkeypatch.setattr(context, "is_running", is_running)
    obs = _FakeObserver()
    with pytest.raises((RuntimeError, ValueError), match=match):
        pa.annotate(VALID_SAME_ARGS, observer=obs)
    assert obs.events == []


# ---- end-to-end same & paired save with old-value prefill ----

def test_same_mode_prefills_saves_without_nameplate_and_emits_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    w, h = _expected_frame_size()
    cap = _FakeCapturer(window=42, frame=np.zeros((h, w, 3), dtype=np.uint8))
    _install_fake_capture(monkeypatch, cap)
    sample = _sample((50.0, 60.0))
    _install_fake_minimap(monkeypatch, sample)

    # Single-floor annotation must never call nameplate locate.
    import src.decision.v09 as v09
    monkeypatch.setattr(v09, "locate", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("locate called in same mode")))

    profile = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
    from src.decision.loadout import resolve
    resolved = resolve(profile, "assassin", "assassin_main", execute=False)
    from tools.patrol_setup import settings as patrol_settings
    opts = patrol_settings(resolved, "same")
    existing = Bounds(left=20.0, right=90.0, y=60.0, tolerance=2.0, patrol_left=30.0, patrol_right=80.0, height_tolerance=5.0)
    save_bounds("mscw_classic", "assassin_main", sample, existing, opts, replace_current=True)

    seen: dict = {}

    def _act(session) -> None:
        seen["initial_bounds"] = session._build_state_payload()["initial_bounds"]
        handler = _FakeHandler()
        session._handle_save(
            handler,
            {"left": 18.0, "right": 110.0, "y": 60.0, "tolerance": 3.0,
             "patrol_left": 28.0, "patrol_right": 100.0, "height_tolerance": 6.0},
        )
        status, payload = handler.responses[-1]
        assert status == 200 and payload["ok"] is True
        seen["saved_path"] = payload["path"]

    obs = _FakeObserver()
    state = _drive_session(monkeypatch, patrol_bounds_editor, "PatrolBoundsEditorSession", _act, observer=obs)
    try:
        meta = pa.annotate(VALID_SAME_ARGS, observer=obs)
    finally:
        _join_and_assert_closed(state)

    assert cap.grab_calls == 1
    assert seen["initial_bounds"]["left"] == 20.0
    assert seen["initial_bounds"]["right"] == 90.0
    saved_path = Path(seen["saved_path"])
    assert saved_path.is_file()
    assert tmp_path in saved_path.parents
    assert "config/maps/patrol_bounds" in saved_path.as_posix()
    assert [k for k, _ in obs.events] == ["annotating", "annotation_saved"]
    assert obs.events[1][1] == {"mode": "same", "bounds": meta["bounds"]}
    assert meta["bounds"]["left"] == 18.0 and meta["bounds"]["right"] == 110.0


def test_paired_mode_requires_nameplate_prefills_saves_and_emits_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    w, h = _expected_frame_size()
    cap = _FakeCapturer(window=42, frame=np.zeros((h, w, 3), dtype=np.uint8))
    _install_fake_capture(monkeypatch, cap)
    sample = _sample((50.0, 80.0))
    _install_fake_minimap(monkeypatch, sample)

    import src.decision.v09 as v09
    monkeypatch.setattr(
        v09,
        "locate",
        lambda *a, **kw: (_ for _ in ()).throw(
            NameplateUnavailable(0.3, 0.2, {"plate_score": 0.7, "plate_margin": 0.1})
        ),
    )
    obs_missing = _FakeObserver()
    with pytest.raises(ValueError, match="无法唯一定位角色名牌"):
        pa.annotate(VALID_PAIRED_ARGS, observer=obs_missing)
    assert obs_missing.events == []
    assert cap.grab_calls == 1

    # Pre-seed an existing paired record in the original store layout under tmp_path.
    cap.grab_calls = 0
    monkeypatch.setattr(v09, "locate", lambda *a, **kw: (500, 400))
    from tools.paired_setup import PairedSetup
    profile = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
    from src.decision.loadout import resolve
    resolved = resolve(profile, "assassin", "assassin_main", execute=False)
    from tools.patrol_setup import settings as patrol_settings
    opts = patrol_settings(resolved, "same")
    opts["plate_offset"] = resolved["vision"]["detection"]["motion"]["support"]["plate_offset"]
    old_pair = {
        "upper": {"left": 20.0, "right": 90.0, "y": 40.0, "patrol_left": 28.0, "patrol_right": 82.0, "height_tolerance": 5.0, "tolerance": 2.0},
        "lower": {"left": 15.0, "right": 110.0, "y": 80.0, "patrol_left": 25.0, "patrol_right": 100.0, "height_tolerance": 5.0, "tolerance": 2.0},
        "rope_x": 55.0,
    }
    seeder = PairedSetup("mscw_classic", "assassin_main", opts, (500, 400))
    seeder.sample = sample
    seeder.save(old_pair)

    new_pair = copy.deepcopy(old_pair)
    new_pair["rope_x"] = 60.0
    seen: dict = {}

    def _act(session) -> None:
        payload = session._build_state_payload()
        seen["previous"] = payload["previous"]
        seen["plate"] = payload["plate"]
        handler = _FakeHandler()
        session._handle_save(handler, new_pair)
        status, resp = handler.responses[-1]
        assert status == 200 and resp["ok"] is True

    obs = _FakeObserver()
    state = _drive_session(monkeypatch, paired_editor, "PairedEditorSession", _act, observer=obs)
    try:
        meta = pa.annotate(VALID_PAIRED_ARGS, observer=obs)
    finally:
        _join_and_assert_closed(state)

    assert cap.grab_calls == 1
    assert seen["previous"] == old_pair
    assert seen["plate"] == {"x": 500.0, "y": 400.0}
    saved_files = list(seeder.directory.glob("map_*.json"))
    assert saved_files
    assert tmp_path in saved_files[0].parents
    assert json.loads(saved_files[0].read_text(encoding="utf-8"))["pair"] == new_pair
    assert [k for k, _ in obs.events] == ["annotating", "annotation_saved"]
    assert obs.events[1][1] == {"mode": "paired", "pair": new_pair}
    assert meta["pair"] == new_pair


# ---- cancel, close, timeout, parent-exit & missing minimap ----

@pytest.mark.parametrize("end_status,match", [
    ("cancelled", "用户已取消"),
    ("closed", "已关闭，未保存"),
])
def test_browser_cancel_and_close_abort_without_saving(monkeypatch, tmp_path, end_status, match):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    w, h = _expected_frame_size()
    _install_fake_capture(monkeypatch, _FakeCapturer(window=42, frame=np.zeros((h, w, 3), dtype=np.uint8)))
    _install_fake_minimap(monkeypatch, _sample())

    obs = _FakeObserver()
    state = _drive_session(
        monkeypatch,
        patrol_bounds_editor,
        "PatrolBoundsEditorSession",
        lambda session: session._finish(end_status),
        observer=obs,
    )
    try:
        with pytest.raises(patrol_bounds_editor.EditorCancelled, match=match):
            pa.annotate(VALID_SAME_ARGS, observer=obs)
    finally:
        _join_and_assert_closed(state)
    assert [k for k, _ in obs.events] == ["annotating"]


def test_missing_minimap_fails_before_annotating(monkeypatch):
    w, h = _expected_frame_size()
    _install_fake_capture(monkeypatch, _FakeCapturer(window=42, frame=np.zeros((h, w, 3), dtype=np.uint8)))
    _install_fake_minimap(monkeypatch, None)
    obs = _FakeObserver()
    with pytest.raises(ValueError, match="小地图"):
        pa.annotate(VALID_SAME_ARGS, observer=obs)
    assert obs.events == []


def test_observer_stop_callback_error_and_timeout_shutdown_editor(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    w, h = _expected_frame_size()
    _install_fake_capture(monkeypatch, _FakeCapturer(window=42, frame=np.zeros((h, w, 3), dtype=np.uint8)))
    _install_fake_minimap(monkeypatch, _sample())

    for trigger, expected in (
        (lambda o: o.set_reason("paused"), "paused"),
        (lambda o: o.set_reason("interlock"), "interlock"),
        (lambda o: o.set_raise(RuntimeError("boom")), "interlock"),
    ):
        obs = _FakeObserver()

        def _act(session, trigger=trigger, obs=obs) -> None:
            time.sleep(0.05)
            trigger(obs)

        state = _drive_session(monkeypatch, patrol_bounds_editor, "PatrolBoundsEditorSession", _act, observer=obs)
        try:
            with pytest.raises(RuntimeError, match=expected):
                pa.annotate(VALID_SAME_ARGS, observer=obs)
        finally:
            _join_and_assert_closed(state)
        assert [k for k, _ in obs.events] == ["annotating"]

    # Short timeout from job config must surface TimeoutError without annotation_saved.
    from src.decision import loadout as loadout_mod
    real_resolve = loadout_mod.resolve

    def _short_timeout(profile, job=None, character=None, *, execute=False, **kwargs):
        res = real_resolve(profile, job, character, execute=execute, **kwargs)
        res["loadout"]["job"]["patrol_bounds"]["editor_timeout_sec"] = 0.05
        return res

    monkeypatch.setattr(loadout_mod, "resolve", _short_timeout)
    obs_timeout = _FakeObserver()
    state = _drive_session(monkeypatch, patrol_bounds_editor, "PatrolBoundsEditorSession", lambda _s: None, observer=obs_timeout)
    try:
        with pytest.raises(TimeoutError, match="超时"):
            pa.annotate(VALID_SAME_ARGS, observer=obs_timeout)
    finally:
        _join_and_assert_closed(state)
    assert [k for k, _ in obs_timeout.events] == ["annotating"]


def test_parent_eof_aborts_annotation_subprocess():
    script = (
        "import sys, time, types\n"
        "from tools import patrol_worker\n"
        "ann_mod = types.ModuleType('tools.patrol_annotation')\n"
        "def fake_annotate(argv, *, observer=None):\n"
        "    observer.event('annotating')\n"
        "    deadline = time.monotonic() + 5.0\n"
        "    while time.monotonic() < deadline:\n"
        "        reason = observer.stop_reason()\n"
        "        if reason:\n"
        "            raise RuntimeError(f'巡航边界标定已中止 ({reason})')\n"
        "        time.sleep(0.02)\n"
        "    raise AssertionError('EOF was not observed')\n"
        "ann_mod.annotate = fake_annotate\n"
        "sys.modules['tools.patrol_annotation'] = ann_mod\n"
        f"sys.argv = ['tools.patrol_worker', '--annotate-only', *{VALID_SAME_ARGS!r}]\n"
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
    try:
        proc.stdin.write(b"ping\n")
        proc.stdin.flush()
        first = proc.stdout.readline()
        assert json.loads(first.decode("utf-8")) == {"kind": "annotating"}
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        rest = proc.stdout.read()
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
    assert rc == 1
    events = _parse_jsonl(first + rest)
    assert [e["kind"] for e in events] == ["annotating", "error"]
    assert events[1]["reason"] == "interlock"
    assert "interlock" in events[1]["message"]
