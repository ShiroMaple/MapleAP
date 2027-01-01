"""Mutual TLS and genuine MCP calls on loopback only. No game, real logs or LAN."""
import asyncio
import json
import ssl
import time
from zipfile import ZipFile

import pytest

mcp = pytest.importorskip("mcp")
pytest.importorskip("cryptography")
if not hasattr(mcp, "Client"):
    pytest.skip("The optional observer requires MCP SDK v2", allow_module_level=True)

from src.telemetry import storage
from src.telemetry.model import RunModel
from tools import mapleap_pair as pair, mapleap_share as share

LOCAL = "127.0.0.1"


@pytest.mark.parametrize("address", ("0.0.0.0", "localhost", "::", "*", "8.8.8.8", "224.0.0.9", 1))
def test_reject_nonlocal_or_implicit_hosts(address):
    with pytest.raises(ValueError):
        pair.issue(address, LOCAL)
    with pytest.raises(ValueError):
        pair.issue(LOCAL, address)


def test_pairing_expiry_limits_role_and_malformed_inputs():
    service, reader = pair.issue(LOCAL, LOCAL)
    with pytest.raises(ValueError):
        pair.issue(LOCAL, LOCAL, seconds=share.MAX_VALIDITY+1)
    for change in ({"role": "reader"}, {"expires": time.time()-1}, {"port": 5000},
                   {"port": True}, {"host": "192.168.0.2"}, {"schema": 12}):
        with pytest.raises(ValueError):
            share.check(dict(service, **change), "host")
    with pytest.raises(ValueError):
        share.context(reader, "host")
    with pytest.raises(ValueError):
        share.context(service, "reader")


def test_bundle_only_distributes_server_identity(tmp_path):
    fake = tmp_path / "handout.exe"
    fake.write_bytes(b"placeholder")
    p = pair.package(tmp_path / "pair", fake, LOCAL, LOCAL, seconds=600)
    reader = json.loads((p.parent / pair.READER).read_text("ascii"))
    with ZipFile(p) as bundle:
        assert set(bundle.namelist()) == {"MapleAP-Share.exe", share.TICKET}
        service = json.loads(bundle.read(share.TICKET))
        assert reader["key"] != service["key"]
        assert service["role"] == "host" and service["ca"] == reader["ca"]
        assert reader["certificate"] not in service.values()
    with pytest.raises(FileExistsError):
        pair.package(tmp_path / "pair", fake, LOCAL, LOCAL, seconds=600)


def test_host_cancel_never_listens(tmp_path, monkeypatch):
    host, _ = pair.issue(LOCAL, LOCAL)
    (tmp_path / share.TICKET).write_text(json.dumps(host), encoding="ascii")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(share, "serve_once", lambda *_a, **_kw: pytest.fail("Started without consent"))
    assert share.main() == 0
    assert not list(tmp_path.glob("MapleAP-Diagnosis-*"))


def test_pair_gets_latest_three_through_mcp_and_cannot_reconnect(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "msap.log").write_text(
        "2026-12-28 10:14:22 [INFO] MSAP v0.28.6 on win32\n"
        "2026-12-28 10:15:00 [INFO] 未能核对角色。private-test-value\n", encoding="utf-8")
    for seg in (1, 2, 3):
        model = RunModel(run_id=str(seg)*32, console_id="a"*32, segment_id=seg, mode="classic",
                         profile="classic_cn", execute=False, started=0)
        model.stop("startup_failed", 1, dict(phase="minimap", status="marker_missing"))
        data = model.snapshot(1, time.time())
        data["raw_name"] = "private-test-value"
        storage.write(tmp_path, data)

    async def run():
        host, reader = pair.issue(LOCAL, LOCAL)
        ready = asyncio.Event()
        task = asyncio.create_task(share.serve_once(host, tmp_path, tmp_path, ready=ready.set))
        await asyncio.wait_for(ready.wait(), 5)
        report = await pair.fetch(reader)
        await asyncio.wait_for(task, 5)
        assert report["source_ip"] == LOCAL and len(report["runs"]) == 3
        assert report["log"]["signals"][-1]["signals"] == ["identity_unmatched"]
        assert report["selection"]["run_id"] == "3"*32
        event = report["runs"][0]["explanation"]["event"]
        assert event["status"] == "marker_missing" and event["phase"] == "minimap"
        assert "private-test-value" not in str(report)
        with pytest.raises(OSError):
            await asyncio.open_connection(LOCAL, host["port"])

    asyncio.run(run())


def test_unpaired_tls_is_rejected_before_observation_then_authorized_client_succeeds(tmp_path, monkeypatch):
    async def run():
        host, reader = pair.issue(LOCAL, LOCAL)
        _, stranger = pair.issue(LOCAL, LOCAL, port=host["port"])
        # Even a client who has the public CA cannot use their unrelated key.
        stranger["ca"] = host["ca"]
        called = []
        original = share.metadata

        def observe(*args):
            called.append(1)
            return original(*args)

        monkeypatch.setattr(share, "metadata", observe)
        ready = asyncio.Event()
        task = asyncio.create_task(share.serve_once(host, tmp_path, tmp_path, ready=ready.set))
        await asyncio.wait_for(ready.wait(), 5)
        try:
            conn, stream = await asyncio.open_connection(
                LOCAL, host["port"], ssl=pair.context(stranger, "reader"), server_hostname=LOCAL)
        except (OSError, ssl.SSLError):
            pass
        else:
            try:
                assert not await asyncio.wait_for(conn.read(1), 4)
            except (OSError, ssl.SSLError):
                pass
            finally:
                stream.close()
        assert not called and not task.done()
        report = await pair.fetch(reader)
        await asyncio.wait_for(task, 4)
        assert called == [1] and report["selection"] == {"status": "idle"}

    asyncio.run(run())


def test_timeout_closes_without_reading_the_directory_or_producing_report(tmp_path, monkeypatch):
    async def run():
        host, _ = pair.issue(LOCAL, LOCAL)
        monkeypatch.setattr(share, "WAIT_LIMIT", 0.1)
        monkeypatch.setattr(share, "metadata", lambda *_: pytest.fail("Read before pairing"))
        with pytest.raises(TimeoutError):
            await share.serve_once(host, tmp_path, tmp_path)
        with pytest.raises(OSError):
            await asyncio.open_connection(LOCAL, host["port"])
        assert not list(tmp_path.iterdir())

    asyncio.run(run())
