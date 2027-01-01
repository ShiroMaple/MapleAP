"""The journal and live observer must agree without importing another client's HUD."""
import json

import numpy as np
import pytest

from src.core.config import config
from src.telemetry.classic_evidence import ClassicEvidence
from src.telemetry.combat_review import CombatReview, journal_limits, review_recording


def _sequence(profile, case="direct"):
    observer = ClassicEvidence(profile)
    for i, size in enumerate((36, 36, 12), 1):
        image = np.zeros((300, 400, 3), np.uint8)
        image[92:100, 125:175] = 255
        image[93:99, 126:174] = 0
        image[94:98, 127:127+size] = (0, 250, 0)
        hit = dict(box=[132, 120, 168, 155], species="blue_snail", score=.95)
        row = dict(frame=i, player=[55, 155], xy=[5, 10], detected=1, target=hit,
                   action="wait", sent="wait", time=10.+i*.2)
        if i == 3 and case == "moved":
            row["xy"] = [10, 10]
        if i == 3 and case == "predicted":
            row["target"] = dict(hit, predicted=True)
        if i <= 2 and case == "missing":
            image.fill(0)
        row["frame_time"] = row["time"]
        hits = [hit]
        if case == "overlap":
            hits.append(dict(hit, species="other", box=[138, 120, 174, 155]))
        row["inference"] = observer.observe(row, image, hits, row["time"])
        if i == 2:
            row.update(action="attack", sent="attack", press_time=row["time"]+.05)
        yield row


@pytest.mark.parametrize("case", ("direct", "moved", "predicted", "missing", "overlap"))
def test_classic_feedback(tmp_path, case):
    profile = config.profile_data("classic_cn")
    rows = list(_sequence(profile, case))
    for source in (profile, "classic_cn", "mscw_classic"):
        review = CombatReview.from_profile(source, execute=True)
        for row in rows:
            review.accept("decision", row)
            review.accept("execution", row)
        result = review.finish()
        assert result["summary"]["sent"] == 1
        assert result["summary"]["hp_drop"] == (source != "mscw_classic" and case == "direct")
    stats = dict(profile="classic_cn", frames=len(rows), execute=True, combat_review=journal_limits(profile))
    (tmp_path/"summary.json").write_text(json.dumps(stats), encoding="utf8")
    (tmp_path/"trial.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf8")
    assert review_recording(tmp_path)["summary"]["hp_drop"] == (case == "direct")
