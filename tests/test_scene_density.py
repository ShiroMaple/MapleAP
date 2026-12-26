from dataclasses import asdict
import pytest

from src.scene.aggregate import DensitySettings, Platform, aggregate, fixed_segment
from tools.score_scene import score


CFG = DensitySettings(.5, 2, 10, .92, 100, 50, 30, 10, 8)
REF = Platform(100, 900, 500, 300)


def mob(x, vx=0, y=300, state="visible", identity=1):
    return dict(id=identity, velocity=[vx, 0], box=[x-10, y-20, x+10, y], strength=.8,
                observed=state in ("visible", "tentative"), state=state)


def floor(*tracks):
    return aggregate(tracks, CFG, REF)["platform"]


def test_density_excludes_other_platforms_and_ignores_identity():
    group = [mob(50), mob(950), mob(400, y=280), mob(390, 30), mob(780, -50), mob(550), mob(350, -30)]
    g = floor(*group)
    assert g["observed"] == 4 and g["in_range"] == 1
    assert g["left"]["closing"] == g["left"]["entering"] == 1
    assert g["right"]["closing"] == 1 and g["right"]["entering"] == 0
    assert g["left"]["nearest_px"] == 110 and g["right"]["nearest_px"] == 50
    assert g["zones"]["range"]["observed"] == 1 and g["forecast"]["range"]["observed"] == 2
    assert g == floor(*(dict(t, id=i) for i, t in enumerate(reversed(group))))
    assert aggregate(group, CFG)["platform"] is None
    assert sum(b["observed"] for b in g["zones"].values()) == 4


def test_merge_split_memory_and_duplicates():
    a, b = mob(450), mob(480)
    assert floor(a, b)["observed"] == 2
    merged = floor(a, dict(a, id=2), mob(450, state="occluded"))
    assert (merged["observed"], merged["inferred"], merged["in_range"]) == (1, 1, 1)
    assert floor(b, a)["observed"] == 2
    missing = floor(mob(460, 50, state="masked"), mob(640, -150, state="predicted"))
    assert missing["inferred"] == 2 and missing["in_range"] == missing["entering"] == 0
    assert missing["confirmed_in_range"] == 0 and missing["nearest_px"] is None
    assert missing["forecast"]["range"]["inferred"] == 2
    assert floor()["inferred"] == 0


def test_approaching_vs_departing_and_range_gates():
    assert floor(mob(390, 30))["entering"] == 1
    assert floor(mob(390, -30))["entering"] == 0
    assert floor(mob(390, 9))["closing"] == 0
    assert floor(mob(600, state="tentative"))["confirmed_in_range"] == 0
    assert floor(mob(600))["confirmed_in_range"] == 1
    assert floor(mob(500))["in_range"] == 0
    assert floor(dict(mob(550), box=[540, 100, 560, 300]))["in_range"] == 0
    assert floor(mob(890, 60))["forecast"]["far_right"]["observed"] == 0
    with pytest.raises(ValueError):
        Platform(500, 600, 700, 300)


def row(i, tracks, view="stable", reset=False):
    return dict(seq=i, captured=i*.1, view=view, streams={"test": dict(reset=reset, tracks=tracks)})


def test_reference_does_not_cross_resets_or_unreliable_frames():
    rows = [row(0, [], "reference", True), row(1, []), row(2, [], "shift", True),
            row(3, [], "reference", True), row(4, [], reset=True), row(5, [])]
    assert [fixed_segment(rows, i) for i in range(6)] == [(0,2), (0,2), None, (3,4), (4,6), (4,6)]


def test_group_scoring_counts_empty_frames_and_censors_unfinished_tails():
    rows = [row(i, tracks) for i, tracks in enumerate([[mob(480)], [mob(470, state="predicted")],
            [], [mob(600)], [mob(650)], [], [mob(700, state="predicted")]])]
    report = dict(frames=rows, density_settings=asdict(CFG), sequence_sha256="source")
    labels = dict(sequence_sha256="source", platform=asdict(REF), spans=[
        dict(first=0, last=0, count=1, occupied=True), dict(first=1, last=2, count=0, occupied=False),
        dict(first=3, last=3, count=1, occupied=True), dict(first=4, last=4, count=0, occupied=False),
        dict(first=6, last=6, count=0, occupied=False)])
    result = score(report, labels, "test")
    assert result["count_mae"] == 1/6 and result["empty_false_positive_rate"] == .25
    assert result["range_accuracy"] == 1 and result["range_false_positive_rate"] == 0
    assert result["disappearance"] == [dict(first_empty_seq=1, cleared_after_sec=.1),
                                       dict(first_empty_seq=4, cleared_after_sec=None, censored=True)]
    rows[2]["view"] = "uncertain"
    with pytest.raises(ValueError):
        score(report, labels, "test")


def test_edge_memory_only_for_a_recently_observed_same_floor_track():
    from dataclasses import replace
    cfg = replace(CFG, motion_window=5)
    hidden = dict(mob(907, 50, state="predicted"), trail=[[880, 300], [895, 300]])
    g = aggregate([hidden], cfg, REF)["platform"]
    assert g["inferred"] == 1 and g["in_range"] == g["observed"] == 0
    for outside in [dict(hidden, trail=[[902, 300]]), dict(hidden, trail=[[890, 200]]),
                    dict(hidden, box=[905, 280, 925, 300]), mob(907, 50)]:
        assert aggregate([outside], cfg, REF)["platform"]["inferred"] == 0


def test_adaptive_motion_discounts_stops_reversals_and_boundary_exits():
    from dataclasses import replace
    cfg = replace(CFG, motion_window=4)

    def estimate(xs):
        t = dict(mob(xs[-1], 50), trail=[[x, 300] for x in xs], times=[0, .1, .2, .3])
        return aggregate([t], cfg, REF)["projections"][0]

    assert estimate([375, 380, 385, 390])["future_x"] == 415
    assert estimate([390, 395, 390, 390])["future_x"] == 390
    assert estimate([875, 880, 885, 890])["future_x"] == 890
    assert 390 < estimate([385, 390, 390, 390])["future_x"] < 415


def test_appearance_delay_uses_clock_and_excludes_memory():
    from benchmarks.mobs.scenes.compare import compare
    rows = [row(0, [mob(480, state="predicted")]), row(1, []), row(2, [mob(490)])]
    rows[-1]["captured"] = .184
    report = dict(frames=rows, density_settings=asdict(CFG), sequence_sha256="sample")
    labels = dict(sequence_sha256="sample", platform=asdict(REF), appearances=[dict(first=0, last=2)],
                  spans=[dict(first=0, last=2, count=1, occupied=True)])
    result = compare(report, labels, "test")
    assert result["appearances"] == [dict(first_reviewable=0, first_exact_count=2, elapsed_ms=184)]
    labels["appearances"][0]["last"] = 1
    assert compare(report, labels, "test")["appearances"][0]["elapsed_ms"] is None
