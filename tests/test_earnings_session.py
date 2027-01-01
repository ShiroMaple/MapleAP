"""No desktop, capture, keyboard, persisted configuration or player images."""
from __future__ import annotations

from copy import deepcopy
import gc
import json
from threading import Event
from time import monotonic, sleep
from weakref import ref

import pytest

from src.core.config import config
from src.earnings import history, session
from src.earnings.report import clean_report, role_key
from src.earnings.settlement import apply_settlement
from src.telemetry import runtime
from src.telemetry.reader import Monitor
from tests.test_earnings_reader import _hud, _inventory


def wait_for(predicate, timeout=3.):
    limit = monotonic()+timeout
    while not predicate():
        if monotonic() >= limit:
            pytest.fail("Timed out waiting for the accounting worker")
        sleep(.005)


@pytest.fixture
def profile(tmp_path, monkeypatch):
    from src.earnings import wallet
    monkeypatch.setattr(wallet, "load_wallet", lambda *_: None)
    monkeypatch.setattr(history, "directory", lambda: tmp_path / "rates")
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path/"mcp"))
    monkeypatch.delenv("MAPLEAP_TELEMETRY", raising=False)
    monkeypatch.delenv("MAPLEAP_EFFICIENCY", raising=False)
    raw = config.profile_data("mscw_classic")
    raw["loadout"] = {"character": {"character": "PRIVATE"}}
    return raw


@pytest.fixture
def records(profile, tmp_path):
    live = []

    def start(**kwargs):
        value = session.RunAccounting("mscw_classic", profile, kwargs.pop("mode", "patrol"),
                                      False, started=10., root=tmp_path, clock=lambda: 10., **kwargs)
        live.append(value)
        return value
    yield start
    for item in live:
        item.finish(timeout=3)


def offer(account, frame, at):
    old = account.stats["reads"] + account.stats["reused"]
    account.offer(frame, at)
    wait_for(lambda: account.stats["reads"]+account.stats["reused"] > old)


def test_crops_rate_limit_busy_severe_and_no_retained_frame(records, profile):
    worker = records()
    cfg = profile["earnings"]
    frame = _hud(cfg)
    source = ref(frame)
    worker.offer(frame, 10, load=2)
    worker.offer(frame, 11)
    assert worker.stats["prepared"] == 0
    worker.offer(frame[:50], 12)
    worker.offer(frame, 13)
    assert worker.stats["skipped_shape"] == 1
    worker.offer(frame, 14, load=1)
    wait_for(lambda: worker.stats["reads"] == 1)
    worker.offer(frame, 16)
    offer(worker, frame, 18)
    assert worker.stats["reads"] == worker.stats["reused"] == 1
    del frame
    gc.collect()
    assert source() is None
    report = worker.finish(at=21.)
    assert report["final"] and worker.saved
    assert report["reader"]["prepared"] == 2
    assert 0 < report["reader"]["bytes_copied"] < 1024*32
    assert report["reader"]["skipped_load"] == 1
    assert report["reader"]["wallet_status"] == "inventory"
    assert report["earnings"]["exp"] == 243789
    assert report["earnings"]["exp_gain"] == 0
    assert worker.finish(at=50.) == report
    assert not worker._worker.is_alive()


def test_moving_inventory_tracks_confirmed_changes_but_keeps_absolute_amounts_private(records, profile):
    worker = records()
    for i, value in enumerate(["2,100,111", "2,100,111", "2,100,130", "2,100,130"]):
        frame = _inventory(profile["earnings"], value, offset=(-60+i, -52), comma_width=4)
        offer(worker, frame, 10+i*2)
    result = worker.finish(at=16.)
    assert result["earnings"]["meso_change"] == 19 and result["earnings"]["meso"] == 2100130
    public = clean_report(result, public=True)
    assert public["reader"]["wallet_status"] == "read"
    assert "meso" not in public["earnings"]
    result["reader"]["wallet_status"] = "PRIVATE"
    assert "wallet_status" not in clean_report(result, public=True)["reader"]


def test_slow_recognizer_has_only_a_replaceable_slot(records, profile, monkeypatch):
    worker = records()
    read = worker.reader.read
    stalled, release = Event(), Event()

    def slow(fields):
        stalled.set()
        assert release.wait(4)
        return read(fields)

    frame = _hud(profile["earnings"])
    monkeypatch.setattr(worker.reader, "read", slow)
    try:
        worker.offer(frame, 10)
        assert stalled.wait(3)
        for stamp in range(12, 42, 2):
            worker.offer(frame, stamp)
        assert worker._slot[0] == 40 and worker.stats["skipped_busy"] == 14
        worker.finish(at=42, timeout=0)
        worker.offer(frame, 44)
        assert worker._slot[0] == 40
    finally:
        release.set()
    completed = worker.finish(timeout=3)
    assert completed["final"] and completed["earnings"]["quality"]["samples"] == 2
    assert completed["reader"]["reads"] == completed["reader"]["reused"] == 1


def test_manual_handoff_does_not_credit_unfocused_gains(records, profile):
    worker = records(mode="manual")
    cfg = profile["earnings"]
    worker.focus(True, 12.)
    offer(worker, _hud(cfg), 13.)
    offer(worker, _hud(cfg), 16.)
    worker.focus(False, 18.)
    worker.focus(True, 28.)
    newer = _hud(cfg, "245,000", "36.33")
    offer(worker, newer, 29.)
    offer(worker, newer, 31.)
    worker.focus(False, 33.)
    result = worker.finish(36.)
    e = result["earnings"]
    assert e["active_sec"] == 11 and e["elapsed_sec"] == 26 and e["paused"]
    assert e["exp_gain"] == 0 and e["quality"]["exp_coverage_sec"] == 5
    assert result["reader"]["reads"] == 2


@pytest.mark.parametrize("selection", ("classic_cn", "mscw_modern", "other"))
def test_unsupported_layout_never_touches_an_enabled_reader(selection, profile):
    assert not session.reader_for(selection, profile).enabled
    assert not session.reader_for("mscw_classic", dict(profile, keyboard_layout=selection)).enabled


@pytest.mark.parametrize("flag,cli,enabled", [
    ("0", True, False), ("1", False, True), ("x", False, False), (None, True, True), (None, False, False)])
def test_opt_out_and_independent_local_history(profile, monkeypatch, flag, cli, enabled):
    if flag is not None:
        monkeypatch.setenv("MAPLEAP_EFFICIENCY", flag)
    with runtime.observe_run(profile="mscw_classic", mode="stationary", execute=False, enabled=False) as writer:
        prep = writer.prepare_accounting(profile, requested=cli)
        acc = writer.start_accounting(profile, None, requested=cli, reader=prep)
        assert (acc is not None) == enabled == (prep is not None)
        if enabled:
            assert acc.reader is prep
            writer.event("running")
        writer.finish("finished")
    assert bool(history.recent(history.directory(), "mscw_classic")) == enabled
    assert Monitor().get_status()["status"] == "idle"


def test_mcp_access_is_numeric_restricted_and_bound_to_run(profile):
    with runtime.observe_run(profile="mscw_classic", mode="patrol", execute=False) as writer:
        acc = writer.start_accounting(profile, None, requested=True)
        writer.event("running")
        offer(acc, _hud(profile["earnings"]), monotonic())
        reader = Monitor()
        wait_for(lambda: bool(reader.get_metrics(writer.run_id).get("efficiency")))
        assert not reader.get_metrics(writer.run_id)["efficiency"]["final"]
        writer.finish("finished")
    result = reader.get_metrics(writer.run_id)["efficiency"]
    assert result["final"] and result["id"] == writer.run_id
    assert not {"trend", "meso"} & result["earnings"].keys()
    assert "PRIVATE" not in str(result) and "role_key" not in result
    assert acc.report["role_key"] == role_key("mscw_classic", "PRIVATE")
    assert "PRIVATE" not in str(acc.report)
    assert clean_report(result, public=True) == result
    original = reader._select(writer.run_id)
    for key, value in (("id", "b"*32), ("profile", "classic_cn"), ("mode", "manual"), ("execute", True)):
        status, data = deepcopy(original)
        data["efficiency"][key] = value
        reader._select = lambda *_: (status, data)
        assert "efficiency" not in reader.get_metrics(writer.run_id)


def test_history_roundtrip_settlement_never_changes_base(records, tmp_path):
    first = records().finish(at=130.)
    key = first["id"]
    file = tmp_path / "mscw_classic" / (key+".json")
    original = file.read_bytes()
    assert history.recent(tmp_path, "classic_cn") == []
    assert history.recent(tmp_path, "mscw_classic") == [(first, {})]
    second = dict(first, started_at=first["started_at"]-10, id="c"*32)
    history.save_report(tmp_path, second)
    assert history.recent(tmp_path, "mscw_classic", limit=1) == [(first, {})]
    with pytest.raises(ValueError):
        history.save_report(tmp_path, first)
    with pytest.raises(ValueError):
        history.save_items(tmp_path, dict(first, mode="manual"), {})
    items = dict(meso_start=1500, meso_end=2020, consumables=[
        dict(name="Example", quantity=3, unit_price=11)])
    history.save_items(tmp_path, first, items)
    report, saved = history.recent(tmp_path, "mscw_classic")[0]
    e = apply_settlement(report["earnings"], saved)
    assert e["net_estimate"] == 487 and report == first and file.read_bytes() == original
    sidecar = file.with_suffix(".items.json")
    for bad in (b"null", b"[2]", b"{"*1024, b" "*(history._MAX_FILE+1)):
        sidecar.write_bytes(bad)
        assert history.recent(tmp_path, "mscw_classic")[0] == (report, None)
    assert file.read_bytes() == original
    file.write_bytes(json.dumps(dict(first, profile="classic_cn")).encode())
    assert history.recent(tmp_path, "mscw_classic") == [(second, {})]


def test_public_contract_ignores_illegal_fields_and_dangerous_destinations(records, tmp_path):
    report = records().finish(at=12.)
    for patch in (dict(profile="../"), dict(id="oops"), dict(schema=True), dict(final=False), dict(execute=1)):
        with pytest.raises(ValueError):
            history.save_report(tmp_path, dict(report, **patch))
    assert not list(tmp_path.rglob("*.partial"))
    with pytest.raises(ValueError):
        history.recent(tmp_path, "../mscw")
    assert role_key("mscw", "Name") == role_key("mscw_classic", "Name")
    assert role_key("mscw", "Name") != role_key("mscw_modern", "Name")
    private = dict(report, unsafe="SECRET", combat={"sent":True},
                   earnings=dict(report["earnings"], meso=123, exp=float("inf"),
                        trend=[dict(t=1, exp_gain=5, name="SECRET")]*500))
    result = clean_report(private)
    assert "SECRET" not in str(result) and result["combat"]["sent"] is None
    assert result["earnings"]["exp"] is None and len(result["earnings"]["trend"]) == 1
    assert "meso" not in clean_report(private, public=True)["earnings"]


def test_disk_or_gui_failure_cannot_fault_a_control_session(records, monkeypatch):
    class Broken:
        def event(self, *_args, **_kwargs):
            raise ValueError()

    def fail(*args):
        raise OSError("unwritable")

    monkeypatch.setattr(history, "_write", fail)
    account = records(observer=Broken())
    result = account.finish(15.)
    assert result["final"] and not account.saved and account.stats["errors"] >= 2
