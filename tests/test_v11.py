import json
from unittest.mock import patch

import pytest

from benchmarks.mobs.v11.audit import audit, review_queue, score, timeline
from benchmarks.mobs.v11.protocol import SECONDS, VERSION
from tools.trial_v11 import SinglePlatform, V10Pipeline


@pytest.fixture
def trial():
    assert SECONDS == 120
    rows = [dict(frame=i+1, time=50+i/4, action="wait", reason="empty", phase="combat",
                 platform={"x": 1}, mobs=2, eligible=False, world_x=1, target_dx=None, sent="idle")
            for i in range(SECONDS*4)]
    return dict(start=50, version=VERSION, seconds=SECONDS, settings_sha256="test",
                errors=[], gap_sec=.5, cooldown_sec=.5, scan_interval=.3, rows=rows,
                stats=dict(mode="execute", stop="deadline", supply={"hp_sent": 4}))


def evaluate(trial, **review):
    return score(trial, timeline(trial, lambda _: True), review)


def test_no_truth_from_policy_or_other_floors(trial):
    report = evaluate(trial)
    assert report["review_hints_sec"] == {"no_target": 120}
    assert report["seconds"]["unknown"] == 120
    assert report["air_pct"] is report["exp_min"] is None
    assert report["missed_pct_of_reviewed_opportunities"] is None


def test_missed_even_when_policy_says_empty(trial):
    trial["rows"][0]["sent"] = "attack"
    trial["rows"][2]["sent"] = "attack"
    report = evaluate(trial, ranges=[[1, 100, "empty"], [101, 200, "effective"],
                                     [201, 250, "missed"], [251, 300, "blocked"]],
                      exp_delta=90, no_intervention=True, same_platform=True, attacks={"1": "hit"})
    assert report["seconds"] == dict(empty=25, effective=25, missed=12.5, blocked=12.5, unknown=45)
    assert report["missed_while_no_target_sec"] == 12.5
    assert report["missed_pct_of_reviewed_opportunities"] == 33.33
    assert report["exp_min"] == 45 and report["potion_keys_min"]["hp_sent"] == 2
    assert report["air_pct"] is None and report["unresolved"] == 1
    assert evaluate(trial, attacks={"1": "hit", "3": "air"})["air_pct"] == 50


def test_lost_images_and_gaps(trial):
    del trial["rows"][1:5]
    frames = timeline(trial, lambda n: n != 8)
    report = score(trial, frames, {"ranges": [[1, 480, "empty"]]})
    assert report["seconds"]["unknown"] == 1.5
    assert report["seconds"]["empty"] == 118.5


@pytest.mark.parametrize("case", ["focus", "human_required", "read_only", "travel", "short"])
def test_exclude_invalid_trials(trial, case):
    if case == "read_only":
        trial["stats"]["mode"] = case
        trial["rows"][1]["sent"] = "attack"
    elif case == "travel":
        trial["rows"][1]["phase"] = "switch"
    elif case == "short":
        del trial["rows"][10:]
    else:
        trial["stats"]["stop"] = case
    result = evaluate(trial, exp_delta=100, same_platform=True, no_intervention=True)
    assert not result["full_round"] and result["exp_min"] is None and not result["attacks"]


def test_bad_labels(trial):
    with pytest.raises(ValueError):
        evaluate(trial, ranges=[[1, 3, "empty"], [3, 4, "missed"]])
    with pytest.raises(ValueError):
        evaluate(trial, attacks={"1": "hit"})
    trial["rows"][1]["time"] = trial["rows"][0]["time"]
    with pytest.raises(ValueError):
        evaluate(trial)


def test_queue_distinguishes_cooldown_and_progress(trial):
    def queue():
        return review_queue(trial, timeline(trial, lambda _: True))
    for r in trial["rows"]:
        r.update(target_dx=10, reason="approach", sent="right")
    assert queue()[0]["first"] == 1
    for r in trial["rows"]:
        r["world_x"] = r["frame"]
    assert not queue()
    for r in trial["rows"]:
        r.update(reason="cooldown", eligible=True)
    assert not queue()


def test_review_bound_to_recording(tmp_path, trial):
    (tmp_path / "trial.json").write_text(json.dumps(trial))
    assert audit(tmp_path)["seconds"]["unknown"] == 120
    assert "/*DATA*/" not in (tmp_path / "review.html").read_text()
    p = tmp_path / "other.json"
    p.write_text('{"trial": "different"}')
    with pytest.raises(ValueError):
        audit(tmp_path, p)


def test_unexpected_travel_stops_before_publish():
    pipe = SinglePlatform.__new__(SinglePlatform)
    pipe.route = pipe.stop_reason = None
    with patch.object(V10Pipeline, "step", return_value=dict(action="up")):
        pipe.step(None, 0)
    assert pipe.stop_reason == "unexpected_travel"


def test_compare_preserves_failures_and_separates_settings(trial):
    from benchmarks.mobs.v11.compare import compare
    a = dict(evaluate(trial, same_platform=True, no_intervention=True, exp_delta=12), trial="a")
    b = dict(a, trial="b", exp_min=12, attacks=2, air=1)
    c = dict(a, trial="c", stop="focus", clean_round=False)
    d = dict(a, trial="d", settings="other")
    first, second = compare([a, b, c, d])
    assert first["attempts"] == 3 and first["clean"] == 2 and first["exp_min"] == 9
    assert first["air_pct"] == 50 and first["unknown_sec"] == 240
    assert second["attempts"] == 1 and second["air_pct"] is None
    with pytest.raises(ValueError):
        compare([a, a])


def test_startup_and_interrupted_attack(trial):
    first, last = trial["rows"][0], trial["rows"][-1]
    first.update(action="pause", reason="warning_startup")
    first.pop("target_dx")
    last.update(sent="deadline", pressed_action="attack")
    assert not review_queue(trial, timeline(trial, lambda _: True))
    assert evaluate(trial)["unresolved"] == 1
