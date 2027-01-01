"""Local human annotations never alter the journal or the machine assessment."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.replay import verdicts as notes
from src.replay.verdicts import VerdictBook, VerdictError, load_verdicts
from src.telemetry.combat_review import review_combat


def recording(directory):
    rows = [dict(frame=n, time=n / 10, action="attack", sent=sent, name="PRIVATE", key="PRIVATE")
            for n, sent in ((7, "attack"), (8, "dry_attack"), (20, "discarded"), (41, "attack"))]
    report = review_combat(rows, profile="classic_cn", execute=True, config=None)
    path = directory / "trial.json"
    path.write_text(json.dumps(dict(rows=rows, stats=dict(mode="execute"))), encoding="utf8")
    return report


def test_round_trip_explicit_unknown_is_distinct_from_not_yet_labelled(tmp_path):
    report = recording(tmp_path)
    before = deepcopy(report)
    raw = (tmp_path / "trial.json").read_bytes()
    book = VerdictBook(tmp_path, report)
    assert book.values == load_verdicts(tmp_path) == {}
    assert [p.name for p in tmp_path.iterdir()] == ["trial.json"]
    book.set(7, "hit")
    book.set(41, "unknown")
    assert load_verdicts(tmp_path) == book.values == {7: "hit", 41: "unknown"}
    book.set(7, "miss")
    book.set(41, None)
    assert VerdictBook(tmp_path, report).values == {7: "miss"}
    assert report == before and (tmp_path / "trial.json").read_bytes() == raw
    assert sorted(p.name for p in tmp_path.iterdir()) == ["attack_verdicts.json", "trial.json"]
    payload = json.loads((tmp_path / "attack_verdicts.json").read_bytes())
    assert payload["labels"] == [[7, "miss"]]
    assert all(token not in str(payload) for token in ("PRIVATE", str(tmp_path), "action_only", "attack"))
    copy = book.values
    copy[8] = "unknown"
    assert book.values == {7: "miss"}


def test_validated_attacks_only_never_accept_dry_or_discarded_rows(tmp_path):
    report = recording(tmp_path)
    book = VerdictBook(tmp_path, report)
    for frame in (True, 7.0, 8, 20, "7", -7, 0):
        with pytest.raises(VerdictError):
            book.set(frame, "hit")
    for label in (False, "label", "attack", [], "HIT"):
        with pytest.raises(VerdictError):
            book.set(7, label)
    report["attacks"].append(dict(frame=8, intent="attack"))
    with pytest.raises(VerdictError):
        VerdictBook(tmp_path, report)
    assert not (tmp_path / "attack_verdicts.json").exists()


def test_independent_recordings_and_stale_editor_do_not_transfer_labels(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    one = VerdictBook(a, recording(a))
    two = VerdictBook(b, recording(b))
    one.set(7, "hit")
    old = (a / "attack_verdicts.json").read_bytes()
    (b / "attack_verdicts.json").write_bytes(old)
    assert load_verdicts(b) == {}
    with pytest.raises(VerdictError):
        two.set(41, "miss")
    assert (b / "attack_verdicts.json").read_bytes() == old
    (a / "trial.json").write_bytes(b"{}")
    assert load_verdicts(a) == {}
    with pytest.raises(VerdictError):
        one.set(41, "unknown")
    assert (a / "attack_verdicts.json").read_bytes() == old


def test_concurrent_editors_merge_distinct_attacks_and_never_silently_replace_same_attack(tmp_path):
    data = recording(tmp_path)
    a, b = (VerdictBook(tmp_path, data) for _ in range(2))
    a.set(7, "hit")
    b.set(41, "unknown")
    assert load_verdicts(tmp_path) == {7: "hit", 41: "unknown"}
    b.set(7, "miss")
    with pytest.raises(VerdictError):
        a.set(7, "unknown")
    assert load_verdicts(tmp_path) == {7: "miss", 41: "unknown"}


@pytest.mark.parametrize("corruption", [
    "invalid", "oversize", "version", "duplicate", "duplicate_field", "frame", "text", "extra",
])
def test_unrecognized_notes_are_never_replaced(tmp_path, corruption):
    report = recording(tmp_path)
    book = VerdictBook(tmp_path, report)
    book.set(7, "hit")
    file = tmp_path / "attack_verdicts.json"
    meta = json.loads(file.read_bytes())
    malformed = {
        "invalid": b"[",
        "oversize": b"x" * (notes._MAX_BYTES + 1),
        "version": json.dumps(dict(meta, schema=True)).encode(),
        "duplicate": json.dumps(dict(meta, labels=[[7, "hit"], [7, "miss"]])).encode(),
        "duplicate_field": b'{"labels":[],' + file.read_bytes()[1:],
        "frame": json.dumps(dict(meta, labels=[[False, "hit"]])).encode(),
        "text": json.dumps(dict(meta, labels=[[7, "PRIVATE"]])).encode(),
        "extra": json.dumps(dict(meta, arbitrary="PRIVATE")).encode(),
    }[corruption]
    file.write_bytes(malformed)
    assert load_verdicts(tmp_path) == {}
    with pytest.raises(VerdictError):
        VerdictBook(tmp_path, report)
    with pytest.raises(VerdictError):
        book.set(7, "miss")
    assert file.read_bytes() == malformed


def test_failed_atomic_replace_and_quota_keep_prior_notes_and_remove_staging(tmp_path, monkeypatch):
    book = VerdictBook(tmp_path, recording(tmp_path))
    book.set(7, "hit")
    with monkeypatch.context() as patch:
        patch.setattr(notes, "_MAX_LABELS", 1)
        with pytest.raises(VerdictError):
            book.set(41, "miss")
    monkeypatch.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(VerdictError):
        book.set(7, "miss")
    assert load_verdicts(tmp_path) == book.values == {7: "hit"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["attack_verdicts.json", "trial.json"]


def test_classic_and_sharded_domains_change_when_the_journal_changes(tmp_path):
    report = recording(tmp_path)
    (tmp_path / "trial.json").rename(tmp_path / "trial.jsonl")
    summary = tmp_path / "summary.json"
    summary.write_bytes(b"{}")
    classic = VerdictBook(tmp_path, report)
    classic.set(41, "unknown")
    assert load_verdicts(tmp_path) == {41: "unknown"}
    summary.write_bytes(b'{"execute":false}')
    assert load_verdicts(tmp_path) == {}
    other = tmp_path / "other"
    other.mkdir()
    report = recording(other)
    (other / "rows").mkdir()
    part = other / "rows" / "part-000001.jsonl"
    part.write_bytes(b"{}")
    VerdictBook(other, report).set(41, "miss")
    assert load_verdicts(other) == {41: "miss"}
    part.write_bytes(b'{"elapsed":2}')
    assert load_verdicts(other) == {}


def test_unrelated_directory_or_reparse_point_cannot_be_used_as_destination(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    report = recording(real)
    for bad in (tmp_path, "../real", "https://host", "\\\\host\\share"):
        assert load_verdicts(bad) == {}
        with pytest.raises(VerdictError):
            VerdictBook(bad, report)
    book = VerdictBook(real, report)
    file = real / "attack_verdicts.json"
    file.write_bytes(b"PRIVATE")
    native = Path.lstat
    monkeypatch.setattr(Path, "lstat", lambda p: (
        SimpleNamespace(st_mode=0o120000) if p == file else native(p)))
    with pytest.raises(VerdictError):
        book.set(41, "hit")
    assert file.read_bytes() == b"PRIVATE"
