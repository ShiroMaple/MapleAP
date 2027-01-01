"""Synthetic observations only. No detector, input, capture or journal writes."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest
import yaml

from src.telemetry.combat_review import (
    CombatReview, clean_combat_review, journal_limits, review_combat, review_recording,
)


NAME = "mscw_classic"
PRIVATE = "never-export-this-text"


@pytest.fixture(scope="module")
def cfg():
    source = Path(__file__).resolve().parents[1] / "config" / "profiles" / NAME / "loadouts.yaml"
    return yaml.safe_load(source.read_text(encoding="utf8"))["battle_evidence"]


def _track(key=1, x=45):
    return dict(id=key, observed=True, species=PRIVATE, pos=[x, 90], feet=110, age=0)


def _row(frame, at, hp=.83, *, shot=False, **overrides):
    inference = dict(camera_view="stable", camera_compensated=True, target_track_id=1,
                     target_hp=hp, target_hp_measured=True, evidence="direct", bars_seen=1,
                     target_species=PRIVATE, tracks=[_track()], feedback_events=[PRIVATE])
    result = dict(frame=frame, time=at, action="wait", reason="cooldown", inference=inference,
                  sent="idle", character=PRIVATE, target_hp=1.0)
    if shot:
        result.update(sent="attack", pressed_action="attack", press_time=at+.1,
                      execute_at=at+.08, execute_done=at+.2)
    result.update(overrides)
    return result


def _review(cfg, *rows, **kwargs):
    return review_combat(rows, profile=NAME, execute=True, config=cfg, **kwargs)


def test_actual_cooldown_press_matched_to_same_track_after_press(cfg):
    shot = _row(1, 10, shot=True, jump_press_time=10.08, attack_press_time=10.11)
    before = _row(2, 10.05)
    follow = _row(4, 10.46, .57)
    follow["inference"].update(camera_view="shift", camera_compensated=True)
    result = _review(cfg, shot, before, follow, _row(5, 10.5, .22))
    assert result["summary"] == {
        "sent": 1, "planned": 0, "hp_drop": 1, "action_only": 0, "ambiguous": 0,
        "occluded": 0, "pending": 0, "omitted": 0,
    }
    assert result["attacks"] == [
        dict(frame=1, intent="wait", status="hp_drop", reason="measured_drop",
             track_id=1, hp_before=.83, hp_after=.57, evidence_frame=4, elapsed_ms=350),
    ]
    assert clean_combat_review(result) == result
    assert PRIVATE not in json.dumps(result, allow_nan=False)


def test_unpaired_provisional_decisions_and_rejected_sends_are_never_presses(cfg):
    packets = [
        _row(1, 1, action="attack", sent="superseded"),
        _row(2, 2, action="attack", sent="discarded", attack_press_time=2.1),
        _row(3, 3, action="attack", sent="jump", jump_press_time=3.2),
        _row(4, 4, action="attack", sent="dry_attack", attack_press_time=4.2),
        _row(5, 5, action="attack", sent="potion_hp", press_time=5.1),
        _row(6, 6, action="attack", sent="idle", press_time=6.1),
    ]
    result = _review(cfg, *packets)
    assert not result["attacks"] and result["summary"]["planned"] == len(packets)
    review = CombatReview(NAME, execute=False, config=cfg)
    review.add(_row(7, 7, action="attack", shot=True))
    assert review.finish()["summary"]["sent"] == 0


@pytest.mark.parametrize("issue", [
    {"target_hp_measurement": True, "target_hp_measured": False, "target_hp": 1.0},
    {"target_hp": None}, {"target_hp": 1.0}, {"target_hp": 0.0}, {"target_hp": True},
    {"target_hp": float("nan")}, {"bars_seen": 0}, {"evidence": "predicted"},
    {"target_hp_measured": 1},
])
def test_fallback_or_unverified_hp_is_never_a_baseline(cfg, issue):
    shot = _row(1, 0, shot=True)
    shot["inference"].update(issue)
    after = _row(2, .3, .2)
    after["inference"]["feedback_events"] = ["hit_bar:mob:0.2", "possible_kill:mob"]
    entry, = _review(cfg, shot, after)["attacks"]
    assert entry["status"] == "action_only" and entry["reason"] == "no_baseline"
    assert "hp_before" not in entry


@pytest.mark.parametrize("issue,status,reason", [
    ({"target_hp_measured": False}, "action_only", "no_post_bar"),
    ({"target_track_id": 2}, "action_only", "no_post_bar"),
    ({"bars_seen": 0}, "action_only", "no_post_bar"),
    ({"target_hp": .83}, "action_only", "no_measured_drop"),
    ({"tracks": []}, "occluded", "track_lost"),
    ({"tracks": [dict(_track(), observed=False)]}, "occluded", "track_unseen"),
    ({"tracks": [dict(_track(), age=.5)]}, "occluded", "track_unseen"),
    ({"tracks": [dict(_track(), species="other")]}, "ambiguous", "target_conflict"),
    ({"target_pos": [99, 90]}, "ambiguous", "target_conflict"),
    ({"tracks": [_track(), _track(2, 53)]}, "ambiguous", "crowded_target"),
    ({"tracks": [_track(), _track()]}, "ambiguous", "target_conflict"),
    ({"tracks": [_track()]*1000}, "ambiguous", "no_tracking"),
    ({"camera_view": "uncertain"}, "ambiguous", "camera_uncertain"),
    ({"camera_view": "shift", "camera_compensated": False}, "ambiguous", "camera_uncertain"),
    ({"gap_reset": True}, "ambiguous", "tracker_reset"),
    ({"reset_reason": PRIVATE}, "ambiguous", "tracker_reset"),
])
def test_tracking_evidence_is_not_reassigned(cfg, issue, status, reason):
    after = _row(2, .32, .19)
    after["inference"].update(issue)
    result = _review(cfg, _row(1, 0, shot=True), after)
    entry, = result["attacks"]
    assert (entry["status"], entry["reason"]) == (status, reason)
    if status != "action_only":
        assert entry["evidence_frame"] == 2
    assert clean_combat_review(result) == result


def test_independent_followup_window_and_bar_noise_are_strict(cfg):
    horizon = cfg["bar_feedback_sec"]
    shot = _row(1, 3, shot=True)
    for delay, hp, status in [
        (.05, .21, "ambiguous"), (.1, .21, "ambiguous"),
        (.3, round(.83-2*cfg["bar_drop_min"], 5), "action_only"),
        (.1+horizon, .21, "hp_drop"), (.101+horizon, .21, "action_only"),
    ]:
        entry, = _review(cfg, shot, _row(2, 3+delay, hp))["attacks"]
        assert entry["status"] == status


def test_overlap_reused_ids_and_missing_timing_are_not_resolved_by_later_frames(cfg):
    result = _review(cfg, _row(1, 1, shot=True), _row(2, 1.35, shot=True), _row(3, 1.5, .4))
    assert [entry["reason"] for entry in result["attacks"]] == ["concurrent_press"] * 2
    result = _review(cfg, _row(1, 0, shot=True), _row(2, .2, inference=None), _row(3, .3, .23))
    assert result["attacks"][0]["reason"] == "no_tracking"
    for args, reason in [
        (dict(press_time=None), "unknown_time"),
        (dict(jump_press_time=1.02), "unknown_time"),
        (dict(attack_press_time=1.05), "unknown_time"),
        (dict(press_time=1.4, execute_done=1.5), "stale_baseline"),
        (dict(press_time=.9, execute_at=.8), "clock_conflict"),
    ]:
        result = _review(cfg, _row(1, 1, shot=True, **args), _row(2, 1.5, .33))
        assert result["attacks"][0]["reason"] == reason


def test_live_frames_join_out_of_order_and_never_hold_mutable_rows(cfg):
    review = CombatReview(NAME, execute=True, config=cfg)
    decision = _row(1, 2, shot=True, action="attack")
    review.accept("decision", decision)
    assert review.snapshot()["summary"]["sent"] == 0
    review.accept("execution", decision)
    decision["inference"]["tracks"].clear()
    decision["inference"]["target_hp"] = .01
    snapshot = review.snapshot()
    assert snapshot["summary"]["pending"] == 1
    snapshot["attacks"][0]["hp_before"] = .03
    review.accept("decision", _row(3, 2.3, .47))
    assert review.snapshot()["summary"]["hp_drop"] == 1
    review.accept("decision", _row(2, 2.2, .74))
    assert review.snapshot()["attacks"][0]["evidence_frame"] == 2
    result = review.finish()
    review.add(_row(4, 4, shot=True))
    assert result == review.finish() == review.snapshot()
    assert result["attacks"][0]["hp_before"] == .83


def test_bounded_concurrent_deduplication_and_unpaired_receipts(cfg):
    review = CombatReview(NAME, execute=True, config=cfg, capacity=3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(1, 105):
            shot = _row(2*i, 2*i, action="attack", shot=True)
            jobs = [pool.submit(review.accept, kind, shot) for kind in
                    ("execution", "decision", "execution", "decision")]
            for job in jobs:
                job.result()
            review.add(_row(2*i+1, 2*i+.35, .19))
    review.accept("execution", _row(1, 1, shot=True))
    review.accept("execution", _row(210, 210, shot=True))
    summary = review.finish()
    assert summary["summary"] == dict(sent=105, hp_drop=104, planned=104, ambiguous=1,
                                      occluded=0, action_only=0, pending=0, omitted=102)
    assert [e["frame"] for e in summary["attacks"]] == [206, 208, 210]
    assert summary["attacks"][-1]["reason"] == "unpaired_receipt"
    assert clean_combat_review(summary) == summary


def test_disagreeing_duplicate_packets_cannot_turn_into_independent_evidence(cfg):
    for kind, reason in (("decision", "target_conflict"), ("execution", "unknown_time")):
        review = CombatReview(NAME, execute=True, config=cfg)
        review.add(_row(1, 0, shot=True))
        review.accept(kind, _row(1, 0, .61, shot=True, press_time=.15))
        review.add(_row(2, .24, .32))
        assert review.finish()["attacks"][0]["reason"] == reason


def test_shot_does_not_cross_a_stale_decision_or_changed_view(cfg):
    rows = [_row(1, 0, shot=True), _row(2, .2), _row(3, .3, .4)]
    rows[1]["inference"]["camera_compensated"] = False
    assert _review(cfg, *rows)["attacks"][0]["reason"] == "camera_uncertain"
    rows[1] = _row(2, .21, .82)
    rows[1]["inference"].update(target_dx=37)
    rows[1]["target_dx"] = 81
    assert _review(cfg, *rows)["attacks"][0]["reason"] == "target_conflict"


def test_profile_and_layout_isolation(cfg):
    profile = dict(profile_name=NAME, game_version="mscw", keyboard_layout="classic",
                   loadout={"job": {"local_battle": cfg}})
    rows = [_row(1, 1, shot=True), _row(2, 1.4, .33)]
    for source in (NAME, profile, "classic_cn", "mscw_modern", dict(profile, keyboard_layout="modern"),
                   dict(profile, profile_name="classic_cn"), dict(profile, loadout={})):
        review = CombatReview.from_profile(source, execute=True)
        for row in rows:
            review.add(row)
        valid = source in (NAME, profile)
        assert review.finish()["summary"]["hp_drop"] == int(valid)
    assert _review(cfg, *rows, capacity=0)["attacks"] == []


@pytest.fixture
def journal(monkeypatch):
    """Expose a local in-memory recording without privileged Windows links."""
    root = Path(__file__).parent.absolute() / "synthetic-combat-journal"
    table = {}
    opened = []
    dirs = (root, root / "rows")
    attrs = {}
    stat_orig, open_orig, exists_orig = Path.stat, Path.open, os.path.lexists

    def metadata(path, *args, **kwargs):
        if path == root or root in path.parents:
            if path in attrs:
                return attrs[path]
            if path in dirs:
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_size=0)
            if path in table:
                return SimpleNamespace(st_mode=stat.S_IFREG, st_size=len(table[path]))
            raise FileNotFoundError
        return stat_orig(path, *args, **kwargs)

    def stream(path, *args, **kwargs):
        if root in path.parents:
            opened.append(path)
            assert args == ("rb",) and path in table
            return BytesIO(table[path])
        return open_orig(path, *args, **kwargs)

    def exists(path):
        return path in table if isinstance(path, Path) and root in path.parents else exists_orig(path)

    monkeypatch.setattr(Path, "stat", metadata)
    monkeypatch.setattr(Path, "open", stream)
    monkeypatch.setattr(os.path, "lexists", exists)
    manifest = root / "trial.json"
    shard = root / "rows" / "part-000001.jsonl"
    rows = [_row(1, 1, shot=True, action="attack"), _row(2, 1.38, .33)]
    doc = dict(stats=dict(mode="execute", frames=2), profile=NAME, rows=[], row_count=2,
               row_shards=[dict(file="rows/part-000001.jsonl", first_frame=1, last_frame=2, count=2)])
    table[manifest] = json.dumps(doc).encode()
    table[shard] = b"\n".join(json.dumps(r).encode() for r in rows)
    return SimpleNamespace(root=root, manifest=manifest, shard=shard, files=table,
                           doc=doc, rows=rows, opened=opened, attrs=attrs)


def test_recorded_job_limits_and_layout_override_default_review(cfg, journal):
    profile = dict(profile_name=NAME, game_version="mscw", keyboard_layout="classic",
                   loadout={"job": {"local_battle": dict(cfg, secret=PRIVATE)}})
    doc = dict(journal.doc, profile="mscw", keyboard_layout="classic")

    def observed(**changes):
        journal.files[journal.manifest] = json.dumps(dict(doc, **changes)).encode()
        return review_recording(journal.root)["summary"]["hp_drop"]

    frozen = journal_limits(profile)
    assert PRIVATE not in json.dumps(frozen)
    assert observed() == observed(combat_review=frozen) == 1
    assert observed(combat_review=dict(frozen, bar_feedback_sec=.01)) == 0
    for invalid in (None, {}, dict(frozen, enabled=False), dict(frozen, profile="classic_cn"),
                    journal_limits(dict(profile, loadout={})), journal_limits(dict(profile, keyboard_layout="modern"))):
        assert observed(combat_review=invalid) == 0
    for layout in (None, "modern"):
        assert observed(combat_review=frozen, keyboard_layout=layout) == 0
    assert observed(combat_review=frozen, profile="mscw_modern") == 0
    modern = journal_limits(dict(profile, keyboard_layout="modern",
                                 loadout={"job": {"profile": NAME, "local_battle": cfg}}))
    assert observed(combat_review=modern, profile="mscw_modern", keyboard_layout="modern") == 1
    assert observed(combat_review=modern, profile=NAME, keyboard_layout="classic") == 0
    assert observed(combat_review=frozen, game_version="classic_cn") == 0


def test_checked_streams_inline_shards_and_permissionless_history(cfg, journal):
    j = journal
    assert review_recording(j.root) == _review(cfg, *j.rows)
    assert j.opened == [j.manifest, j.shard]
    inline = dict(stats=j.doc["stats"], profile=NAME, rows=j.rows)
    j.files[j.manifest] = json.dumps(inline).encode()
    assert review_recording(j.manifest) == _review(cfg, *j.rows)
    for mode in (None, "read_only", "unknown", True):
        inline["stats"] = {} if mode is None else dict(mode=mode)
        j.files[j.manifest] = json.dumps(inline).encode()
        result = review_recording(j.root)
        assert result["summary"]["planned"] == 1
        assert result["summary"]["sent"] == 0 and not result["attacks"]
    del j.files[j.manifest]
    classic = j.root / "trial.jsonl"
    j.files[classic] = j.files[j.shard]
    assert review_recording(classic)["summary"]["sent"] == 0
    j.files[j.root / "summary.json"] = b'{"profile":"classic_cn","execute":true}'
    result = review_recording(j.root)
    assert result["summary"]["sent"] == 1 and not result["summary"]["hp_drop"]


@pytest.mark.parametrize("error", [
    "truncated", "empty", "unordered", "bad_json", "malformed_shards", "mismatch", "duplicate",
    "traversal", "absolute", "file_link", "directory_link", "junction", "root_reparse",
    "large_manifest", "large_journal", "line_bytes", "line_count", "frame_count", "shard_count",
])
def test_damaged_or_unsafe_recording_never_yields_partial_results(journal, monkeypatch, error):
    from src.replay import review_source as source
    j = journal
    files, part = j.files, j.doc["row_shards"][0]
    if error in ("file_link", "directory_link"):
        path = j.shard if error == "file_link" else j.shard.parent
        j.attrs[path] = SimpleNamespace(st_mode=stat.S_IFLNK, st_size=0)
    elif error in ("junction", "root_reparse"):
        path = j.shard.parent if error == "junction" else j.root
        j.attrs[path] = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    elif error in ("large_manifest", "large_journal"):
        path = j.manifest if error == "large_manifest" else j.shard
        j.attrs[path] = SimpleNamespace(st_mode=stat.S_IFREG, st_size=source._MAX_JOURNAL+1)
    elif error in ("line_bytes", "line_count", "frame_count", "shard_count"):
        key = {"line_bytes": "_MAX_LINE", "line_count": "_MAX_LINES", "frame_count": "_MAX_FRAMES",
               "shard_count": "_MAX_SHARDS"}[error]
        monkeypatch.setattr(source, key, 0 if error == "shard_count" else 1)
    elif error in ("traversal", "absolute"):
        part["file"] = "../out.jsonl" if error == "traversal" else str(j.shard)
    elif error == "mismatch":
        part["count"] += 1
    elif error == "duplicate":
        j.doc["row_shards"].append(part)
    elif error == "malformed_shards":
        j.doc["row_shards"] = {}
    elif error == "bad_json":
        files[j.shard] += b"\n{"
    elif error == "unordered":
        files[j.shard] = b"\n".join(reversed(files[j.shard].splitlines()))
    elif error == "empty":
        files[j.shard] = b""
    else:
        files[j.shard] = files[j.shard].splitlines()[0]
    files[j.manifest] = json.dumps(j.doc).encode()
    with pytest.raises(ValueError):
        review_recording(j.root)
    if error in ("file_link", "directory_link", "junction", "large_journal", "duplicate"):
        assert j.shard not in j.opened
    if error in ("root_reparse", "large_manifest"):
        assert not j.opened


@pytest.mark.parametrize("value", ["//example.invalid/share", "\\\\example.invalid\\share",
                                   "/\\example.invalid/share", "https://example.invalid"])
def test_reject_remote_spelling_before_any_path_lookup(value, monkeypatch):
    from src.replay import review_source as source
    monkeypatch.setattr(source, "_folder", lambda *args: pytest.fail("path lookup"))
    with pytest.raises(ValueError):
        review_recording(value)


def test_untrusted_payload_is_revalidated_and_privacy_filtered(cfg):
    result = _review(cfg, _row(1, 0, shot=True), _row(2, .3, .42))
    extra = deepcopy(result)
    for owner in (extra, extra["summary"], extra["attacks"][0]):
        owner["extra"] = PRIVATE
    assert clean_combat_review(extra) == result
    for key, value in [("status", PRIVATE), ("intent", PRIVATE), ("reason", "target_conflict"),
                       ("hp_before", True), ("hp_after", float("nan")), ("elapsed_ms", -1),
                       ("evidence_frame", 1), ("track_id", PRIVATE)]:
        bad = deepcopy(result)
        bad["attacks"][0][key] = value
        assert clean_combat_review(bad) is None
    assert clean_combat_review(None) is None
    assert clean_combat_review(dict(result, summary=dict(result["summary"], sent=False))) is None
    assert clean_combat_review(dict(result, attacks=[])) is None
