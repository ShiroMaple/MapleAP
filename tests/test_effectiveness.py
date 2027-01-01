"""Offline evidence. No actuator, profile, account, images or game needed."""
import asyncio
import json
import math
from random import Random

import pytest

from src.telemetry import effectiveness, metrics
from src.telemetry.effectiveness import Effectiveness, clean_effectiveness
from src.telemetry.model import RunModel
from src.telemetry.reader import Monitor
from src.telemetry import storage


def run(*, execute=True, **settings):
    e = Effectiveness(started=0, execute=execute)
    e.accept("running", 0, settings)
    return e


def submit(e, frame, t, *, sent="idle", **row):
    row = dict(frame=frame, time=t, decided=t+.05, execute_at=t+.06,
               execute_done=t+.1, sent=sent, **row)
    e.accept("decision", row["decided"], row)
    e.accept("execution", row["execute_done"], row)
    return row


def potion(e, frame, t, resource="hp", baseline=30, **extra):
    return submit(e, frame, t, sent="potion_"+resource, supply="potion_"+resource,
                  press_time=t+.08, **{resource: baseline}, **extra)


def test_attack_opportunities_cooldown_turn_and_receipts_do_not_imply_hits():
    e = run()
    submit(e, 1, 1, action="wait", eligible=True, reason="confirm_crowd_side")
    submit(e, 2, 2, action="attack", eligible=True, sent="left", press_time=2.07)
    submit(e, 3, 3, action="wait", reason="cooldown", eligible=True, sent="attack",
           press_time=3.06, attack_press_time=3.08)
    submit(e, 4, 4, action="attack", eligible=True, sent="attack", press_time=4.08)
    submit(e, 5, 5, action="attack", eligible=False, sent="potion_hp", supply="potion_hp",
           press_time=5.08, hp=49)
    submit(e, 6, 6, action="wait", sent="macro_high", jump_press_time=6.08)
    submit(e, 7, 7, action="wait", sent="macro_high", attack_press_time=7.08)
    a = e.summary(8)["attack"]
    assert a["assessed_frames"] == 5 and a["eligibility_unknown"] == 2
    assert a["eligible_frames"] == 4 and a["eligible_episodes"] == 1
    assert a["eligible_ms"]["sum"] == 4000
    assert a["planned"] == 3 and a["sent"] == 3 and a["sent_while_waiting"] == 2
    assert a["supply_preemptions"] == 1
    assert a["first_press_ms"]["n"] == 1 and a["first_press_ms"]["p50"] == 2080
    assert a["interval_ms"] == dict(n=2, sampled=2, p50=1000, p95=3000, p99=3000, max=3000, sum=4000)
    assert a["cooldown_ms"]["sum"] == a["facing_wait_ms"]["sum"] == 1000
    for key in ("hits", "kills", "experience", "empty_attacks"):
        assert a[key] == "unavailable"


def test_review_only_when_eligible_and_no_priority_or_actual_input():
    e = run()
    for n, (action, reason, sent) in enumerate([
        ("wait", "grace", "idle"), ("attack", "direct", "idle"), ("attack", "direct", "aligned"),
        ("wait", "grace", "await_fresh"), ("wait", "await_support", "idle"), ("wait", "grace", "edge"),
        ("pause", "grace", "buff_recovery"), ("attack", "direct", "discarded"),
        ("attack", "direct", "superseded"), ("pause", "late_scan", "idle"),
        ("wait", "cooldown", "idle"), ("wait", "confirm_crowd_side", "idle"),
        ("pause", "grace", "potion_hp"), ("attack", "direct", "attack"),
        ("left", "approach", "left"), ("wait", "grace", "unreviewed"),
    ], 1):
        submit(e, n, n, eligible=True, action=action, reason=reason, sent=sent)
    submit(e, 17, 17, eligible=True, action="attack", sent="idle", attack_press_time=17.08)
    submit(e, 18, 18, eligible=True, action="pause", supply="potion_hp", sent="supply_discarded")
    submit(e, 19, 19, eligible=False, action="wait", sent="idle")
    e.accept("decision", 20, dict(frame=20, time=20, eligible=True))
    snap = e.summary(20)
    assert snap["attack"]["review_wait_frames"] == 10
    assert snap["attack"]["review_wait_ms"]["sum"] == 10000
    assert snap["attack"]["wait_unknown_frames"] == 2
    for label in ("idle", "attack_idle", "aligned", "await_fresh", "support", "edge", "buff",
                  "discarded", "superseded", "late_scan"):
        assert snap["wait_reasons"][label+"_frames"] == 1
        assert snap["wait_reasons"][label+"_ms"]["sum"] == 1000
    assert clean_effectiveness(snap) == snap


def test_turns_require_explicit_evidence_and_intervening_commands_break_pairs():
    e = run()
    for n, (action, side, sent) in enumerate([
        ("left", "left", "left"), ("attack", "left", "left"), ("wait", None, "idle"),
        ("face_left", None, "face_left"), ("turn", "right", "right"),
        ("attack", "right", "attack"), ("wait", None, "turn_right"),
        ("right", "right", "right"), ("face_right", None, "face_right"),
        ("wait", "right", "right"), ("attack", "left", "right"),
        ("turn", "left", "turn"), ("face_left", None, "dry_face_left"),
        ("attack", None, "left"),
    ], 1):
        submit(e, n, n, action=action, side=side, sent=sent)
    e.accept("manual", 15, {"focused": False})
    e.accept("manual", 16, {"focused": True})
    submit(e, 17, 17, action="face_left", sent="face_left")
    a = e.summary(18)["attack"]
    assert a["turn_sent"] == 7 and a["turn_left"] == 4 and a["turn_right"] == 3
    assert a["turn_pairs"] == 2 and a["same_side_turns"] == 1 and a["turn_unknown"] == 3
    read_only = run(execute=False)
    submit(read_only, 1, 1, action="turn", sent="turn_left")
    assert read_only.summary(1.1)["attack"]["turn_sent"] == 0


@pytest.mark.parametrize("execute,prefix", [(False, ""), (False, "dry_"), (True, "dry_")])
def test_dry_or_read_only_runs_do_not_generate_evidence(execute, prefix):
    e = run(execute=execute, hp_pct=50)
    submit(e, 1, 1, action="attack", sent=prefix+"attack", attack_press_time=1.07, eligible=True)
    submit(e, 2, 2, action="potion_hp", sent=prefix+"potion_hp", press_time=2.07, hp=45)
    submit(e, 3, 3, hp=60)
    snap = e.summary(4)
    assert snap["attack"]["planned"] == snap["hp"]["requests"] == 1
    assert not snap["attack"]["sent"] and not snap["hp"]["sent"]
    assert snap["attack"]["first_press_ms"] is None and snap["hp"]["press_to_rise_ms"] is None


def test_requests_rejections_cooldown_and_real_follow_up_have_distinct_origins():
    e = run(hp_pct=50, mp_pct=50)
    submit(e, 1, 1, hp=50, mp=49, supply="potion_mp", sent="superseded")
    submit(e, 2, 2, hp=39, action="pause", supply="potion_hp", sent="supply_discarded")
    submit(e, 3, 3, hp=37, action="potion_hp", sent="supply_cooldown")
    potion(e, 4, 4, stock={"hp": 10})
    assert e.summary(4.2)["hp"]["pending"] == 1
    submit(e, 5, 4.5, hp=29, stock_hp=9)
    submit(e, 6, 4.9, hp=32, stock_hp=8)
    submit(e, 7, 5.5, hp=95, stock_hp=6)
    snap = e.summary(6)
    hp = snap["hp"]
    assert hp["threshold_readings"] == 7 and hp["below_frames"] == 5 and hp["below_episodes"] == 1
    assert hp["requests"] == 3 and hp["discarded"] == 1 and hp["cooldown"] == 1
    assert hp["sent"] == hp["observed_rise"] == hp["stock_compared"] == hp["stock_decreased"] == 1
    assert hp["unknown"] == hp["pending"] == 0
    assert hp["below_to_request_ms"]["max"] == 50
    assert hp["below_to_press_ms"]["max"] == 2080
    assert hp["request_to_rejection_ms"]["sum"] == 100
    assert hp["rejection_to_press_ms"]["max"] == 1980
    assert hp["press_to_rise_ms"]["max"] == 820
    assert snap["mp"]["superseded"] == 1 and not snap["mp"]["sent"]


def test_pre_press_samples_cannot_explain_a_dose_even_if_received_afterwards():
    e = run(hp_pct=50)
    dose = dict(frame=114, time=11.1, decided=11.30, execute_at=11.35, execute_done=11.46,
                hp=41.5, supply="potion_hp", sent="potion_hp", press_time=11.375)
    e.accept("execution", 11.46, dose)
    e.accept("decision", 11.30, dose)
    for frame, t in [(116, 11.375), (115, 11.23)]:
        e.accept("decision", 11.6, dict(frame=frame, time=t, hp=98))
    assert e.summary(11.7)["hp"]["pending"] == 1
    e.accept("decision", 11.8, dict(frame=117, time=11.454, hp=34.9))
    e.accept("decision", 11.9, dict(frame=119, time=11.688, hp=39.6))
    assert e.summary(11.9)["hp"]["pending"] == 1
    e.accept("decision", 12, dict(frame=120, time=11.782, hp=51.9))
    assert e.summary(12)["hp"]["press_to_rise_ms"]["p50"] == 407


@pytest.mark.parametrize("event,fields", [
    ("observation_gap", {}), ("manual", {"focused": False}), ("await_focus", {}),
    ("stopping", {"reason": "global_stop"}), ("stopped", {"reason": "error"}),
])
def test_interruptions_end_pending_followups_and_never_bridge_delays(event, fields):
    e = run(hp_pct=50)
    submit(e, 1, 1, action="attack", sent="attack", press_time=1.08, position=[1, 2])
    potion(e, 2, 2, position=None)
    e.accept(event, 2.2, fields)
    e.accept("manual", 2.3, {"focused": True})
    submit(e, 3, 3, action="attack", sent="attack", press_time=3.08, hp=90, position=[3, 4])
    snap = e.summary(4)
    assert snap["hp"]["unknown_interrupted"] == 1 and snap["hp"]["observed_rise"] == 0
    assert snap["attack"]["interval_ms"] is None and snap["position"]["recovery_ms"] is None
    assert snap["attack"]["sent"] == (1 if event in ("stopping", "stopped") else 2)
    if event == "observation_gap":
        assert snap["hp"]["threshold_readings"] == 1  # A missing event might change settings.


def test_followup_unknown_no_rise_overlap_and_independent_resources():
    e = run()
    potion(e, 1, 1)
    potion(e, 2, 1.2, resource="mp")
    potion(e, 3, 1.4)
    submit(e, 4, 1.6, hp=29, mp=40)
    hp = e.summary(4)["hp"]
    assert hp["unknown_replaced"] == hp["no_rise_observed"] == 1
    assert e.summary(4)["mp"]["observed_rise"] == 1
    potion(e, 5, 5)
    submit(e, 6, 7.5, hp=90)
    submit(e, 7, 8, hp=40, sent="potion_hp")
    submit(e, 8, 9, sent="potion_hp", press_time=9.08)
    potion(e, 9, 10)
    hp = e.summary(10.5)["hp"]
    assert hp["unknown_no_sample"] == hp["unknown_time"] == hp["unknown_baseline"] == 1
    assert hp["pending"] == 1 and hp["observed_rise"] == 0
    assert hp["sent"] == hp["no_rise_observed"] + hp["unknown"] + hp["pending"] == 6
    assert not hp["threshold_readings"] and not hp["below_frames"]
    assert hp["below_to_press_ms"] is None


def test_rolling_window_uses_receipt_origin_and_a_stable_inclusive_followup_limit():
    e = run(hp_pct=51)
    potion(e, 1, 1)
    submit(e, 2, 1.08 + effectiveness.FOLLOWUP_SEC, hp=80)
    snap = e.summary(11.09, 10)
    assert snap["hp"]["requests"] == 0 and snap["hp"]["sent"] == snap["hp"]["observed_rise"] == 1
    assert snap["hp"]["press_to_rise_ms"]["p50"] == 2000
    snap = e.summary(11.11, 10)
    assert snap["hp"]["observed_rise"] == snap["hp"]["sent"] == 0
    assert snap["hp"]["press_to_rise_ms"] is None
    assert e.summary(11.11)["hp"]["observed_rise"] == 1
    with pytest.raises(ValueError):
        e.summary(12, 15)


def test_explicit_position_loss_and_recovery_no_estimates_from_missing_columns():
    e = run()
    submit(e, 1, 1, position=None)
    submit(e, 2, 2, position=[90, 20])
    submit(e, 3, 3)
    submit(e, 4, 4, position=None)
    submit(e, 5, 5, has_position=False)
    submit(e, 6, 6, position=[5, 22])
    p = e.summary(6.1)["position"]
    assert p["assessed_frames"] == 5 and p["absent_frames"] == 3
    assert p["lost"] == p["recovered"] == 1 and p["recovery_ms"]["sum"] == 2000


def test_live_settings_update_effective_on_its_own_frame_even_if_delivered_last():
    e = run(hp_pct=40)
    submit(e, 1, 1, hp=45)
    submit(e, 2, 2, hp=44)
    potion(e, 3, 3, baseline=43)
    e.accept("settings_applied", 2.1, dict(frame=2, hp_pct=48))
    hp = e.summary(3.2)["hp"]
    assert hp["below_frames"] == 2 and hp["below_episodes"] == 1
    assert hp["below_to_press_ms"]["p50"] == 1080


def test_malformed_press_chain_cannot_be_replaced_by_receipt_time_or_jump_time():
    e = run()
    for n, bad in enumerate((math.nan, math.inf, -1, True, 10**1000, None), 1):
        submit(e, n, n, sent="attack", press_time=bad, jump_press_time=n+.07)
    submit(e, 7, 7, sent="attack", press_time=7.08, attack_press_time=7.04)
    submit(e, 8, 8, sent="attack", press_time=8.11)
    submit(e, 9, 9, sent="attack", press_time=9.08)
    snap = e.summary(10)
    assert snap["attack"]["untimed_sent"] == 8 and snap["attack"]["interval_ms"] is None
    json.dumps(snap, allow_nan=False)


def test_reordered_stream_and_duplicate_retry_match_ordered_baseline():
    baseline, actual = run(hp_pct=50), run(hp_pct=50)
    packets = []
    for n in range(1, 15):
        row = potion(baseline, n, n) if n % 3 == 0 else submit(
            baseline, n, n, hp=80, eligible=True, action="wait", sent="attack", press_time=n+.07)
        packets.extend([("decision", row["decided"], row), ("execution", row["execute_done"], row)])
    Random(24).shuffle(packets)
    for packet in packets:
        actual.accept(*packet)
        actual.summary(15)
    assert actual.summary(15) == baseline.summary(15)
    actual.accept(*packets[0])
    actual.accept("execution", 14, dict(sent="attack"))
    expected = baseline.summary(15)
    expected["integrity"].update(duplicates=1, unframed=1)
    assert actual.summary(15) == expected
    actual.accept("stopped", 15)
    assert actual.summary(15) == expected


def test_bounded_join_and_quantiles_survive_early_evictions_and_polling(monkeypatch):
    monkeypatch.setattr(effectiveness, "JOIN_FRAMES", 5)
    monkeypatch.setattr(metrics, "_MAX_EVENTS", 10)
    monkeypatch.setattr(metrics, "_SAMPLE_LIMIT", 4)
    e = run()
    unpolled = run()
    for n in range(1, 101):
        for item in (e, unpolled):
            submit(item, n, n/10, action="wait", reason="cooldown", sent="attack", press_time=n/10+.07)
        e.summary(10.1)
    assert e.summary(11) == unpolled.summary(11)
    assert e.summary(11, 60)["truncated"] and e.summary(11)["attack"]["sent"] == 100
    assert e.summary(11)["attack"]["interval_ms"]["n"] == 99
    assert e.summary(11)["attack"]["interval_ms"]["sampled"] == 4
    assert len(e._tail) <= 5
    assert all(len(window.events) <= 10 for window in e._series.windows.values())
    e.accept("execution", 11, dict(frame=1, sent="attack", press_time=0.17))
    assert e.summary(11)["integrity"]["late_packets"] == 1 and e.summary(11)["attack"]["sent"] == 100
    assert not e.summary(100, 60)["truncated"] and not e.summary(100, 60)["attack"]["sent"]


def test_projection_never_retains_or_surfaces_unreviewed_strings_and_fields():
    e = run()
    private = "private text"
    original = submit(e, 1, 1, name=private, action=private, position=[127384, 33789],
                      sent="potion_hp", hp=40, press_time=1.08, timing={private: 42})
    original["hp"] = 1
    submit(e, 2, 2, hp=30)
    data = e.summary(4)
    assert not data["hp"]["observed_rise"] and data["hp"]["no_rise_observed"] == 1
    assert clean_effectiveness(data) == data
    assert clean_effectiveness(None) is clean_effectiveness({}) is None
    data["attack"].update(hits=23, kills=private, planned=True, first_press_ms={"n": 1, "p50": private})
    data.update(name=private, hp={"secret": private}, version=1)
    public = clean_effectiveness(data)
    assert public["attack"]["hits"] == public["attack"]["kills"] == "unavailable"
    assert public["attack"]["planned"] is public["attack"]["first_press_ms"]["p50"] is None
    for value in (private, "127384", "33789"):
        assert value not in repr(e._tail) and value not in json.dumps(public)


def model(**thresholds):
    m = RunModel(run_id="a"*32, console_id="b"*32, segment_id=1, profile="mscw_classic",
                 mode="patrol", execute=True, started=0)
    m.accept("running", 0, thresholds)
    return m


def test_mcp_events_are_edges_and_do_not_claim_a_key_press(tmp_path):
    m = model(hp_pct=50, mp_pct=40)
    for n, (hp, request) in enumerate([(50, None), (48, "potion_hp"), (46, "potion_hp"),
                                      (49, "potion_mp"), (50, None), (48, "potion_hp")], 1):
        row = dict(frame=n, hp=hp, mp=38, time=n, decided=n+.05, supply=request,
                   action="pause", reason="late_scan" if n in (2, 3) else "wait",
                   sent="supply_discarded" if n == 2 else "idle")
        m.accept("decision", n+.05, row)
        m.accept("execution", n+.1, row)
    storage.write(tmp_path, m.snapshot(7, 100))
    client = Monitor(tmp_path, clock=lambda: 100)
    events = asyncio.run(client.wait_events("a"*32, timeout_sec=0))["events"]
    assert [e["kind"] for e in events] == [
        "starting", "running", "health_low", "supply_requested", "late_scan", "supply_discarded",
        "supply_requested", "scan_recovered", "health_recovered", "health_low", "supply_requested",
    ]
    requests = [e for e in events if e["kind"] == "supply_requested"]
    assert [e["supply"] for e in requests] == ["potion_hp", "potion_mp", "potion_hp"]
    assert all(e["hp_pct"] == 50 and e["mp_pct"] == 40 and "sent" not in e for e in requests)
    assert client.explain_event("a"*32, requests[1]["seq"])["event"] == requests[1]
    for scope in ("total", "window"):
        snap = client.get_metrics("a"*32, 10)[scope]
        assert snap["effectiveness"]["hp"]["requests"] == snap["hp_requests"] == 3
        assert snap["effectiveness"]["mp"]["requests"] == snap["mp_requests"] == 1
        assert snap["effectiveness"]["hp"]["discarded"] == snap["hp_discarded"] == 1
        assert snap["effectiveness"]["hp"]["sent"] == 0


def test_unknown_threshold_missing_reading_and_cut_cannot_invent_recovery():
    m = model()
    m.accept("decision", 1, dict(frame=1, time=1, hp=1))
    m.accept("settings_applied", 2, dict(frame=2, hp_pct=50))
    for n, hp in enumerate((48, None, None, 49, None, 55, 45), 2):
        m.accept("decision", n, dict(frame=n, time=n, hp=hp))
    m.accept("settings_applied", 9, dict(frame=9, hp_pct=40))
    m.accept("decision", 9, dict(frame=9, time=9, hp=45))
    m.accept("decision", 10, dict(frame=10, time=10, hp=35))
    m.dropped_observations(1, 10.5)
    m.accept("decision", 11, dict(frame=11, time=11, hp=90))
    m.accept("decision", 12, dict(frame=12, time=12, hp=5))
    assert [e["frame"] for e in m.events if e["kind"] == "health_low"] == [2, 8, 10]
    assert not any(e["kind"] == "health_recovered" for e in m.events)


@pytest.mark.parametrize("details,hp", [
    ({"status": "health_low", "hp": 13}, 13), ({"status": "health_unreadable"}, None), ({}, 79),
])
def test_stop_status_keeps_history_but_does_not_reuse_previous_hp(tmp_path, details, hp):
    m = model(hp_pct=50)
    m.accept("decision", 1., dict(frame=1, time=1, hp=79))
    reader = Monitor(tmp_path, clock=lambda: 100)
    stop = dict(frame=2, reason="health", binding="SECRET", **details)
    m.accept("stopping", 2, stop)
    for state in ("stopping", "stopped"):
        if state == "stopped":
            m.stop("health", 2.1, stop)
        storage.write(tmp_path, m.snapshot(2.1, 100))
        status = reader.get_status()
        assert status["terminal"]["kind"] == state and status["terminal"]["frame"] == 2
        assert status["decision"]["hp"] == 79 and status["hp"] == hp
        assert status["hp_valid"] is (hp is not None) and not status["readings_current"]
        assert "SECRET" not in json.dumps(status)
    assert [e["kind"] for e in m.events][-2:] == ["stopping", "stopped"]


def test_live_and_replay_match_with_parallel_receipts_and_threshold_edits(tmp_path):
    from src.replay.records import summarize

    rows = [
        dict(frame=1, time=1, decided=1.1, execute_done=1.3, hp=49, eligible=True, position=[1, 2],
             action="wait", reason="cooldown", sent="attack", attack_press_time=1.2),
        dict(frame=2, time=1.1, decided=1.35, execute_done=1.45, hp=39, eligible=False,
             action="potion_hp", sent="potion_hp", press_time=1.4, position=None),
        dict(frame=3, time=1.2, decided=1.5, execute_done=1.55, hp=90, eligible=True,
             action="attack", sent="attack", press_time=1.54, position=[3, 4]),
        dict(frame=4, time=1.6, decided=1.7, execute_done=1.8, hp=45, action="wait",
             settings_applied={"hp_pct": 48}, sent="idle"),
    ]
    m = model(hp_pct=40)
    for r in rows:
        if "settings_applied" in r:
            m.accept("settings_applied", r["decided"], dict(frame=r["frame"], **r["settings_applied"]))
        m.accept("execution", r["execute_done"], r)
        m.accept("decision", r["decided"], r)
    m.stop("global_stop", 1.8)
    trial = dict(profile="mscw_classic", initial_settings={"hp_pct": 40}, hp_pct=48,
                 stats=dict(mode="execute", frames=4, stop="global_stop"), rows=rows)
    journal = tmp_path / "trial.json"
    journal.write_text(json.dumps(trial), encoding="utf8")
    replay = summarize(tmp_path)
    live = m.snapshot(1.8, 100)["total"]["effectiveness"]
    expected = replay["total"]["effectiveness"]
    # Live start and first historically retained capture need not coincide.
    live["coverage_sec"] = expected["coverage_sec"]
    assert live == expected
    assert expected["hp"]["press_to_rise_ms"]["p50"] == 200
    assert expected["attack"]["interval_ms"]["p50"] == 340
    assert expected["position"]["recovery_ms"]["max"] == 100
    assert [e["frame"] for e in replay["events"] if e["kind"] == "health_low"] == [2, 4]
    del trial["initial_settings"]
    journal.write_text(json.dumps(trial), encoding="utf8")
    assert summarize(tmp_path)["total"]["effectiveness"]["hp"]["threshold_readings"] == 1
    trial["initial_settings"] = {"hp_pct": None}
    journal.write_text(json.dumps(trial), encoding="utf8")
    assert summarize(tmp_path)["total"]["effectiveness"]["hp"]["threshold_readings"] == 1
    del rows[-1]["settings_applied"]
    journal.write_text(json.dumps(trial), encoding="utf8")
    assert summarize(tmp_path)["total"]["effectiveness"]["hp"]["threshold_readings"] == 4


def test_classic_exact_capture_and_actual_press_times_take_precedence_over_rounded_fields(tmp_path):
    from src.replay.records import summarize

    (tmp_path/"summary.json").write_text(json.dumps(
        dict(profile="classic_cn", frames=2, stop="completed", execute=True, hp_pct=50)), "utf8")
    rows = [
        dict(frame=1, elapsed=1.0, frame_time=1.0007, decided=1.02341, execute_done=1.04,
             timing=dict(lookup_ms=5, frame_age_ms=23., actuator_ms=18.), hp=35,
             action="potion_hp", sent="potion_hp", press_time=1.02342),
        dict(frame=2, elapsed=1.4, frame_time=1.4007, decided=1.44, execute_done=1.47,
             hp=58, action="attack", sent="attack", press_time=1.45),
    ]
    path = tmp_path/"trial.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), "utf8")
    snap = summarize(tmp_path)["total"]["effectiveness"]
    assert snap["hp"]["below_to_press_ms"]["max"] == 22.72
    assert snap["hp"]["press_to_rise_ms"]["max"] == 377.28
    assert snap["attack"]["assessed_frames"] == 0 and snap["attack"]["sent"] == 1
    assert snap["attack"]["first_press_ms"] is None and not snap["attack"]["untimed_sent"]
    for r in rows:
        for key in ("frame_time", "decided", "execute_done", "press_time"):
            del r[key]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), "utf8")
    old = summarize(tmp_path)["total"]["effectiveness"]
    assert old["hp"]["unknown_time"] == 1 and not old["hp"]["observed_rise"]
    assert old["attack"]["untimed_sent"] == 1
