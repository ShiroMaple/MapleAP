"""Verify visual evidence, uncertain readings and per-window confirmation."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from src.vision.potion_stock import Calibration, PotionStockMonitor, Region
import src.vision.potion_stock as stock_module
from src.vision.stat_checker import run_ocr_on_frame


PROFILE = "inventory-test-profile"
SIZE = (40, 20)
KEYS = ("shift", "end")


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    def locate(path):
        prefix = Path("assets/templates/profiles") / PROFILE
        asset = Path(path)
        assert asset.is_relative_to(prefix) and ".." not in asset.parts
        return str(tmp_path / asset.relative_to(prefix))

    monkeypatch.setattr(stock_module, "resolve_resource_path", locate)

    def marker(name, left, color):
        pixels = np.full((4, 5, 3), color, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / (name + ".png")), pixels)
        return {"box": [left, 0, 5, 4], "template": name + ".png", "min_similarity": 0.98}

    settings = {
        "frame_size": list(SIZE),
        "layout": marker("layout", 0, 48),
        "min_ocr_confidence": 0.9,
        "sample_period_seconds": 0.5,
        "slots": {
            "shift": {
                "item": marker("hp_item", 5, 97),
                "exhausted": marker("hp_exhausted", 5, 170),
                "quantity_box": [6, 4, 13, 9],
                "ocr_zero": True,
            },
        },
    }
    frame = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    frame[:4, :5] = 48
    frame[:4, 5:10] = 97
    return settings, frame


def test_requires_layout_item_and_one_confident_numeric_read(calibration):
    settings, frame = calibration
    reader = Calibration.from_profile(PROFILE, settings, KEYS)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="12", score=0.98)]) == (12, None)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="0", score=0.99)]) == (0, None)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="O", score=0.99)]) == (None, None)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="0", score=0.5)]) == (None, None)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="0", score=0.99)] * 2) == (None, None)
    assert reader.read(frame, lambda _: []) == (None, None)
    assert reader.read(frame[:, :-1], lambda _: pytest.fail("Invalid size must skip OCR")) == (None, None)

    frame[:4, :5] = 0
    assert reader.read(frame, lambda _: pytest.fail("Missing layout must skip OCR")) == (None, None)


def test_explicit_depletion_marker_requires_calibrated_layout(calibration):
    settings, frame = calibration
    reader = Calibration.from_profile(PROFILE, settings, KEYS)
    frame[:4, 5:10] = 170
    assert reader.read(frame, lambda _: pytest.fail("Explicit depletion does not need OCR")) == (0, None)

    frame[:4, :5] = 0
    assert reader.read(frame, lambda _: pytest.fail("Missing layout must skip OCR")) == (None, None)


def test_conflicting_depletion_and_positive_count_is_unknown(calibration):
    settings, frame = calibration
    slot = settings["slots"]["shift"]
    slot["exhausted"] = {**slot["exhausted"], "box": [14, 0, 5, 4]}
    frame[:4, 14:19] = 170
    reader = Calibration.from_profile(PROFILE, settings, KEYS)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="50", score=0.99)]) == (None, None)


def test_numeric_zero_requires_separate_calibration(calibration):
    settings, frame = calibration
    slot = settings["slots"]["shift"]
    del slot["ocr_zero"], slot["exhausted"]
    reader = Calibration.from_profile(PROFILE, settings, KEYS)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="0", score=0.99)]) == (None, None)
    assert reader.read(frame, lambda _: [SimpleNamespace(text="12", score=0.99)]) == (12, None)


@pytest.mark.parametrize("suffix", ("positive", "screen_capture_kit"))
def test_mscw_classic_reads_real_shortcut_counts_from_native_window_pixels(suffix):
    repository = Path(__file__).resolve().parents[1]
    fixture_dir = Path(__file__).with_name("fixtures") / "potion_stock"
    profile = "mscw_classic"
    profile_file = repository / "config" / "profiles" / "mscw.yaml"
    settings = yaml.safe_load(profile_file.read_text(encoding="utf-8"))["vision"]["potion_stock"]
    width, height = settings["frame_size"]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    assets = repository / "assets" / "templates" / "profiles" / profile

    def place(box, image):
        pixels = cv2.imread(str(image))
        assert pixels is not None
        Region.read(box, (width, height)).crop(frame)[:] = pixels

    place(settings["layout"]["box"], assets / settings["layout"]["template"])
    for key, slot in settings["slots"].items():
        place(slot["item"]["box"], assets / slot["item"]["template"])
        place(slot["quantity_box"], fixture_dir / f"{key}_{suffix}.png")

    reader = Calibration.from_profile(profile, settings, KEYS)
    assert reader.read(frame, run_ocr_on_frame) == (33, 38)
    assert reader.read(frame[1:], lambda _: pytest.fail("Wrong window size must skip OCR")) == (None, None)
    slot = settings["slots"]["shift"]
    place(slot["quantity_box"], fixture_dir / "shift_restocked.png")
    assert reader.read(frame, run_ocr_on_frame) == (13, 38)
    Region.read(slot["item"]["box"], (width, height)).crop(frame)[:] = 0
    assert reader.read(frame, run_ocr_on_frame) == (None, 38)


@pytest.mark.parametrize("source, expected", [("zero_native", 0), ("zero_window", 0), ("eight_native", 8)])
def test_mscw_classic_shift_zero_eight_and_blank_are_distinct(source, expected):
    repository = Path(__file__).resolve().parents[1]
    settings = yaml.safe_load((repository / "config/profiles/mscw.yaml").read_text())["vision"]["potion_stock"]
    width, height = settings["frame_size"]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    quickbar = Path(__file__).with_name("fixtures") / "potion_stock" / f"shift_{source}.png"
    frame[651:729, 934:1082] = cv2.imread(str(quickbar))

    reader = Calibration.from_profile("mscw_classic", settings, KEYS)
    assert reader.read(frame, run_ocr_on_frame)[0] == expected
    frame[662:687, 939:972] = frame[662:687, 1009:1042]
    assert reader.read(frame, run_ocr_on_frame)[0] is None


def test_mscw_classic_real_restock_reading_rearms_depletion_alarm():
    from src.decision import grinding, movement
    from src.decision.battle_map import BattleMapController
    from src.decision.resources import PotionRule, Resource

    repository = Path(__file__).resolve().parents[1]
    profile = "mscw_classic"
    settings = yaml.safe_load((repository / "config/profiles/mscw.yaml").read_text())["vision"]["potion_stock"]
    width, height = settings["frame_size"]
    fixture_dir = Path(__file__).with_name("fixtures") / "potion_stock"
    zero = np.zeros((height, width, 3), dtype=np.uint8)
    zero[651:729, 934:1082] = cv2.imread(str(fixture_dir / "shift_zero_native.png"))
    restocked = zero.copy()
    slot = settings["slots"]["shift"]
    assets = repository / "assets/templates/profiles" / profile
    Region.read(slot["item"]["box"], (width, height)).crop(restocked)[:] = cv2.imread(
        str(assets / slot["item"]["template"])
    )
    Region.read(slot["quantity_box"], (width, height)).crop(restocked)[:] = cv2.imread(
        str(fixture_dir / "shift_restocked.png")
    )

    monitor = PotionStockMonitor()
    controller = BattleMapController()
    limits = grinding.Limits(movement.Limits(0.35, 3, 2, 1, 0.5, 1), PotionRule(41, 1), PotionRule(40, 1))

    def observe(pixels, sequence):
        return monitor.observe(
            pixels, profile=profile, window_id=100, sequence=sequence, captured_at=sequence / 2,
            settings=settings, potion_keys=KEYS,
        )

    for index, (pixels, expected_stock, expected_alerts) in enumerate((
        (zero, 0, (Resource.HP,)),
        (zero, 0, ()),
        (restocked, 13, ()),
        (zero, 0, (Resource.HP,)),
    )):
        for sequence in (2 * index + 1, 2 * index + 2):
            observe(pixels, sequence)
            assert monitor._worker is not None
            monitor._worker.join(timeout=5)
            assert not monitor._worker.is_alive()
        inventory = observe(pixels, sequence)
        assert inventory is not None
        assert inventory.hp == expected_stock
        decision, _ = controller.step(
            now=sequence / 2, captured_at=sequence / 2, sequence=sequence,
            profile=profile, observed_map="battle", approved_map="battle", map_ready=True,
            route=None, waypoint_index=0, waypoint=None, position=None, target=None,
            health=(100, 100), blocked=False, limits=limits, inventory=inventory,
            window_id=100, potion_keys=KEYS,
        )
        assert decision.alerts == expected_alerts
        assert decision.action is grinding.Action.HOLD


def test_monitor_corroborates_distinct_frames_but_resets_for_new_window(calibration):
    settings, frame = calibration
    monitor = PotionStockMonitor(ocr=lambda _: [SimpleNamespace(text="0", score=0.99)])

    def observe(seq, at, hwnd=100, keys=KEYS):
        return monitor.observe(
            frame, profile=PROFILE, window_id=hwnd, sequence=seq, captured_at=at, settings=settings, potion_keys=keys,
        )

    assert observe(1, 0) is None
    assert monitor._worker is not None
    monitor._worker.join(timeout=2)
    assert observe(1, 0) is None
    assert observe(2, 0.6) is None
    assert monitor._worker is not None
    monitor._worker.join(timeout=2)
    depleted = observe(2, 0.6)
    assert depleted is not None
    assert depleted.captured_at == 0.6
    assert depleted.hp == 0
    assert observe(3, 1.2, hwnd=101) is None


def test_rebound_keys_require_two_fresh_reads_of_the_new_slot(calibration):
    settings, frame = calibration
    monitor = PotionStockMonitor(ocr=lambda _: [SimpleNamespace(text="0", score=0.99)])

    def observe(seq, keys):
        return monitor.observe(
            frame, profile=PROFILE, window_id=100, sequence=seq, captured_at=seq * 0.5,
            settings=settings, potion_keys=keys,
        )

    for seq in (1, 2):
        assert observe(seq, KEYS) is None
        monitor._worker.join(timeout=2)
    assert observe(2, KEYS).hp == 0
    assert observe(3, ("home", "end")) is None

    switched = ("home", "shift")
    for seq in (4, 5):
        assert observe(seq, switched) is None
        monitor._worker.join(timeout=2)
    updated = observe(5, switched)
    assert (updated.hp, updated.mp) == (None, 0)


def test_monitor_cannot_combine_reads_across_a_long_capture_gap(calibration):
    settings, frame = calibration
    monitor = PotionStockMonitor(ocr=lambda _: [SimpleNamespace(text="0", score=0.99)])
    for seq, captured_at in ((1, 0), (2, 12)):
        result = monitor.observe(
            frame, profile=PROFILE, window_id=100, sequence=seq, captured_at=captured_at,
            settings=settings, potion_keys=KEYS,
        )
        assert result is None
        assert monitor._worker is not None
        monitor._worker.join(timeout=2)
    assert monitor.observe(
        frame, profile=PROFILE, window_id=100, sequence=2, captured_at=12, settings=settings, potion_keys=KEYS,
    ) is None


def test_verified_depletion_reaches_decision_alert_only_once_on_fresh_map(calibration):
    from src.decision import grinding, movement
    from src.decision.resources import PotionRule, Resource

    settings, frame = calibration
    frame[:4, 5:10] = 170
    monitor = PotionStockMonitor(ocr=lambda _: pytest.fail("Depletion marker is visually confirmed"))
    limits = grinding.Limits(movement.Limits(0.35, 3, 2, 1, 0.5, 2), PotionRule(50, 1), PotionRule(40, 1))

    for seq, at in ((1, 0.0), (2, 0.5)):
        assert monitor.observe(
            frame, profile=PROFILE, window_id=100, sequence=seq, captured_at=at, settings=settings, potion_keys=KEYS,
        ) is None
        assert monitor._worker is not None
        monitor._worker.join(timeout=2)

    inventory = monitor.observe(
        frame, profile=PROFILE, window_id=100, sequence=2, captured_at=0.5, settings=settings, potion_keys=KEYS,
    )
    assert inventory is not None
    scene = grinding.Frame(1.0, True, inventory=inventory)
    snapshot = grinding.Snapshot(1.0, grinding.Session.RUNNING, None, scene)
    initial = grinding.decide(grinding.State(), snapshot, limits)
    repeated = grinding.decide(initial.state, snapshot, limits)
    assert initial.alerts == (Resource.HP,)
    assert repeated.alerts == ()
