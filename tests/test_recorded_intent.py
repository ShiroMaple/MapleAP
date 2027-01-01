"""Offline parity when a live executor changes or replaces the issued plan."""
from copy import deepcopy

import pytest

from src.decision.scene_loop import IntentQueue
from src.earnings.activity import Activity, review_activity
from src.replay.review_source import ReviewSource
from src.replay.records import summarize
from src.telemetry.combat_review import CombatReview, review_recording
from src.telemetry.intent import has_receipt, recorded_intent, remember_intent
from tests.test_earnings_activity import _journal


@pytest.mark.parametrize("shards", [False, True])
def test_replaced_and_overridden_rows_reconcile_with_live_stream(tmp_path, shards):
    activity = Activity(execute=True)
    combat = CombatReview.from_profile("mscw_classic", execute=True)
    q = IntentQueue()

    def emit(kind, row):
        activity.accept(kind, row)
        combat.accept(kind, row)

    def publish(index, action):
        row = dict(frame=index, time=index*.25, decided=index*.25+.03, action=action,
                   eligible=True, reason="grace", side="left", supply=None, sent="superseded")
        remember_intent(row)
        emit("decision", row)
        q.publish(row)
        return row

    first = publish(1, "wait")
    second = publish(2, "attack")
    assert q.replaced is first and first["receipt_replaced"] is True
    emit("execution", q.replaced)
    assert q.get_nowait() is second
    second.update(action="wait", reason="knockback_step", side="right", eligible=False,
                  execute_at=.54, execute_done=.55, sent="right")
    emit("execution", second)
    third = publish(3, "wait")
    assert has_receipt(first) and not has_receipt(third)
    assert recorded_intent(second)["side"] == "left"
    assert second["action"] == "wait"
    _journal(tmp_path, [first, second, third], shards=shards)
    stats = activity.snapshot()
    assert stats["decisions"] == 3 and stats["executions"] == 2 and stats["unpaired_decisions"] == 1
    assert stats["eligible_frames"] == 3
    assert review_activity(tmp_path, execute=True) == stats
    assert combat.finish() == review_recording(tmp_path)
    assert combat.finish()["summary"]["planned"] == 1
    source = ReviewSource(tmp_path)
    frames = source.read_clip(source.clips[0]["id"])["frames"]
    assert frames[0]["execution"]["sent"] == "superseded"
    assert frames[1]["decision"]["action"] == "attack"
    assert frames[1]["decision"]["side"] == "left"
    assert frames[1]["execution"]["sent"] == "right"
    assert not frames[2].get("execution")
    assert summarize(tmp_path)["missing_receipts"] == 1


@pytest.mark.parametrize("untrusted", [
    1, "attack", {"time":0}, {"eligible":0}, {"sent":"attack"}, {"frame":3},
    {"reason": []}, {"action": "x"*200}, {"eligible":{"action":"attack"}},
])
def test_intent_cannot_create_timestamps_press_evidence_or_replace_measured_data(untrusted):
    row = dict(action="wait", frame=2, time=19., sent="superseded", planned_intent=untrusted)
    before = deepcopy(row)
    assert recorded_intent(row) == before and not has_receipt(row)
    assert not has_receipt(dict(row, receipt_replaced=1))
    assert row == before
