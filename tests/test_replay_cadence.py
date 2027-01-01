"""A captured frame and a frame consumed by the planner are different things."""
from hashlib import sha256

import pytest

from src.replay.pixels import _timeline, ReplayError


def _sample():
    tail = [dict(frame=index, time=index / 10, file=f"tail_{index}.jpg") for index in range(1, 6)]
    rows = [dict(frame=index, time=index / 10, reason="empty") for index in (1, 3, 4)]
    return dict(tail=tail, rows=rows, stats=dict(mode="execute", final_only=True))


def test_cadence_filter_preserves_original_clock_and_precedes_limit(tmp_path):
    data = _sample()
    full, available, *_ = _timeline(tmp_path, data, None, sha256())
    assert available == len(full) == 5
    assert [item.history is not None for item in full] == [True, False, True, True, False]
    rows, available, *_ = _timeline(tmp_path, data, 2, sha256(), published_only=True)
    assert available == 3
    assert [(item.index, item.at) for item in rows] == [(1, .1), (3, .3)]


def test_no_published_frame_is_never_silently_replaced_with_a_raw_capture(tmp_path):
    data = _sample()
    data["rows"] = [dict(frame=9, time=1.)]
    with pytest.raises(ReplayError, match="No recorded decision"):
        _timeline(tmp_path, data, None, sha256(), published_only=True)
