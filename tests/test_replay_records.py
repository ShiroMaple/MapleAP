"""Small portable fixtures. No personal captures, Qt, real input or telemetry."""
import json
from pathlib import Path

import pytest

from src.replay.compare import compare
from src.replay.records import summarize
from tools.replay_patrol import main


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), "utf8")
    return path


def _sample(tmp_path, name="case", *, shards=False):
    folder = tmp_path / name
    folder.mkdir()
    rows = []
    for frame in range(102, 106):
        t = 1.+(frame-102)*.125
        rows.append(dict(frame=frame, time=t, decided=t+.281, decision_ms=281.,
                         hp=49., mp=80., reason="late_scan", action="pause",
                         sent="supply_discarded", supply="potion_hp",
                         timing=dict(wait_ms=75, decision_work_ms=130, capture_ms=76)))
    rows.append(dict(frame=114, time=2., decided=2.2, hp=41, action="attack", reason="direct",
                     supply="potion_hp", sent="potion_hp", press_time=2.201,
                     execute_done=2.25, character="SECRET_CHARACTER", file="internal-path"))
    rows.append(dict(frame=120, time=2.6, decided=2.7, hp=51, action="wait", reason="cooldown",
                     sent="attack", attack_press_time=2.71))
    trial = dict(profile="mscw_classic", version="0.19.4", incident=dict(frame=121, time=3.),
                 stats=dict(frames=len(rows), mode="execute", stop="stale_result", captured=10,
                            stop_timing=dict(frame=121, age_ms=359., timing=dict(check_age_ms=359.))),
                 rows=rows)
    if shards:
        for i in (0, 1):
            (folder/f"part-{i}.jsonl").write_text(
                "".join(json.dumps(r)+"\n" for r in rows[3*i:3*i+3]), "utf8")
        trial.update(rows=[], rows_storage="jsonl_shards", row_count=len(rows),
                     row_shards=[dict(file=f"part-{i}.jsonl", count=3) for i in (0, 1)])
    save(folder/"trial.json", trial)
    return folder


def test_recorded_replay_from_inline_or_shards_matches_and_stays_offline(tmp_path, monkeypatch):
    monitor_dir = tmp_path/"disabled"
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(monitor_dir))
    a = _sample(tmp_path)
    b = _sample(tmp_path, "sharded", shards=True)
    report = summarize(a)
    assert report == summarize(b)
    assert not monitor_dir.exists()
    total = report["total"]
    assert total["decisions"] == 6 and total["captures"] == 10
    assert total["hp_sent"] == 1 and total["hp_discarded"] == total["late_scans"] == 4
    assert total["attack_sent"] == total["attack_planned"] == 1
    assert report["consecutive_hp_discarded"] == 4
    assert report["first"]["potion_hp"]["frame"] == 114
    assert report["terminal"]["frame"] == 121 and report["terminal"]["timing"]["check_age_ms"] == 359.
    assert total["stages"]["decision_ms"]["p95"] == 281
    assert "SECRET_CHARACTER" not in json.dumps(report) and "internal-path" not in json.dumps(report)
    measurements = compare(a, b)["measurements"]
    assert measurements["late_fraction"]["delta"] == 0.
    assert measurements["attack_planned"]["before"] == 1
    assert measurements["attack_sent_while_waiting"]["before"] == 1
    assert measurements["attack_sent"]["after"] == 1
    assert measurements["hp_observed_rise"]["before"] == 1
    assert measurements["attack_eligible_frames"] is None
    assert measurements["attack_review_wait_ms_sum"] is None


def test_field_comparison_distinguishes_unobserved_from_zero_and_actual_regression(tmp_path):
    before = _sample(tmp_path, "baseline")
    after = _sample(tmp_path, "candidate")
    for case in (before, after):
        log = json.loads((case/"trial.json").read_bytes())
        for row in log["rows"]:
            row["eligible"] = row["action"] == "attack"
        if case == after:
            receipt = log["rows"][-1]
            receipt["sent"] = "idle"
            del receipt["attack_press_time"]
        save(case/"trial.json", log)
    result = compare(before, after)["measurements"]
    assert result["attack_planned"]["delta"] == 0
    assert result["attack_sent"]["delta"] == -1
    assert result["attack_sent_while_waiting"]["after"] == 0
    assert result["attack_eligible_frames"]["before"] == 1
    assert result["attack_eligible_ms_sum"]["before"] == pytest.approx(600)
    assert result["attack_review_wait_frames"]["before"] == 0
    assert result["hp_discarded"]["before"] == 4


def test_corrupt_logs_not_silently_treated_as_clear(tmp_path):
    case = _sample(tmp_path, shards=True)
    (case / "part-1.jsonl").write_text("", "utf8")
    with pytest.raises(ValueError, match="mismatch"):
        summarize(case)
    folder = _sample(tmp_path, "other")
    data = json.loads((folder/"trial.json").read_bytes())
    data["rows"][1]["frame"] = data["rows"][0]["frame"]
    save(folder/"trial.json", data)
    with pytest.raises(ValueError, match="order"):
        summarize(folder)


def test_classic_keeps_capture_age_separate_from_post_grab_cost_and_read_only(tmp_path):
    save(tmp_path/"summary.json", dict(execute=False, frames=2, stop="completed", version="0.19.1"))
    rows = [dict(frame=1, elapsed=.1, hp=42, mp=88, action="potion_hp", sent="dry_potion_hp",
                 timing=dict(frame_age_ms=191, decision_ms=7, actuator_ms=2)),
            dict(frame=2, elapsed=.3, hp=42, mp=88, action="attack", sent="dry_attack",
                 timing=dict(frame_age_ms=86, decision_ms=3))]
    (tmp_path/"trial.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), "utf8")
    report = summarize(tmp_path)
    assert report["profile"] == "classic_cn"
    total = report["total"]
    assert total["hp_sent"] == total["attack_sent"] == 0
    assert total["dry_attack"] == total["dry_potion_hp"] == 1
    assert total["stages"]["decision_ms"]["p95"] == 191
    assert total["stages"]["combat_ms"]["p95"] == 7
    with pytest.raises(ValueError, match="Incompatible"):
        compare(tmp_path, _sample(tmp_path))


def test_cli_never_overwrites_source_and_only_gates_same_pixels(tmp_path, capsys):
    folder = _sample(tmp_path)
    source = folder/"trial.json"
    original = source.read_bytes()
    assert main(["summary", str(folder), "--out", str(source)]) == 2
    assert source.read_bytes() == original
    assert main(["summary", str(folder), "--out", str(tmp_path/"replay.json")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total"]["decisions"] == 6
    assert main(["compare", str(folder), str(folder), "--require-identical"]) == 2
    recorded = dict(format=1, kind="pixels", profile="mscw_classic", execute=False, mode="same",
                    frames=1, source="full", recording_id="a"*64, calibration_id="b"*64, stop=None,
                    performance=dict(decision_work_ms=dict(p50=30, p95=40, max=50)),
                    rows=[dict(frame=1, published=True, action="left", hp=90)])
    before = save(tmp_path/"before.json", recorded)
    after = save(tmp_path/"after.json", recorded)
    args = ["compare", str(before), str(after), "--require-identical"]
    assert main(args) == 0
    recorded["rows"][0]["action"] = "pause"
    save(after, recorded)
    assert main(args) == 1
    assert compare(before, after)["first_changes"] == [1]
    recorded["recording_id"] = "c"*64
    save(after, recorded)
    assert main(args) == 2


def test_pixel_gate_detects_evidence_change_even_when_action_is_unchanged(tmp_path):
    base = dict(format=1, kind="pixels", profile="mscw_classic", execute=False, mode="same",
                frames=1, source="tail", recording_id="d"*64, calibration_id="e"*64, stop=None,
                performance=dict(decision_work_ms=dict(p50=30, p95=40, p99=45, max=50)),
                cadence="published", rows=[dict(frame=2, published=True, action="pause",
                                                 player_evidence={"plate": "full_pending"})])
    first = save(tmp_path/"first.json", base)
    base["rows"][0]["player_evidence"]["plate"] = "missing"
    second = save(tmp_path/"second.json", base)
    result = compare(first, second)
    assert result["changed_fields"] == {"player_evidence": 1}
    assert result["first_changes"] == [2] and result["compared_evidence"]
    assert result["decision_work_ms"]["p99"]["delta"] == 0
    assert main(["compare", str(first), str(second), "--require-identical"]) == 1
    base["cadence"] = "saved"
    save(second, base)
    with pytest.raises(ValueError, match="selection"):
        compare(first, second)
