from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.core.config import config
from tools.benchmark_mobs import Comparison, mask_side, match, summarize
from tools.mob_dataset import load_frames
from tools.mob_templates import TemplateProbe
from tools.train_mobs import prepare


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "benchmarks/mobs/fixtures.yaml"


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_path", str(tmp_path / "untouched.yaml"))
    monkeypatch.setattr(config, "_config", {})
    return load_frames([FIXTURES])


def test_one_to_one_duplicates_negatives_and_undefined_precision():
    obj = dict(species="test", box=[1, 2, 11, 12], occluded=True)
    predictions = [dict(box=obj["box"], score=v) for v in (0.7, 0.95)]
    pairs = match([obj], predictions, 0.5)
    assert pairs == [{"prediction": 1, "truth": 0, "iou": 1.0}]
    rows = [dict(objects=[obj], predictions=predictions, matches=pairs, ms=2),
            dict(objects=[], predictions=predictions[:1], matches=[], ms=1)]
    result = summarize(rows)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 0)
    assert result["visibility_hits_total"] == {"occluded": [1, 1]}
    assert result["negative_frames"] == result["false_alarm_frames"] == 1
    assert summarize([dict(objects=[obj], predictions=[], matches=[], ms=1)])["precision"] is None


def test_fixture_occlusion_changes_only_annotated_side(isolated):
    _, frames = isolated
    frame = frames[0]
    image = frame.read()
    x1, y1, x2, y2 = frame.objects[0]["box"]
    masked = mask_side(image, frame.objects, "left")
    assert (masked[y1:y2, x1] == 114).all()
    assert np.array_equal(masked[:, x2:], image[:, x2:])
    assert np.array_equal(image, frame.read())


def test_yolo_vs_item_promotion_and_hybrid_parity(isolated):
    profile, frames = isolated
    probe = Comparison(profile, None, None)
    net = probe.net
    raw = np.zeros((1, 4 + len(net.class_names), 32), dtype=np.float32)
    raw[0, :4, 0] = (70, 70, 60, 60)
    raw[0, 4 + net.class_names.index("item"), 0] = 0.99
    assert not net._postprocess(raw, 150, 150, 1, (0, 0), allow_item_promotion=False)
    assert net._postprocess(raw, 150, 150, 1, (0, 0))[0].class_name == "mob"
    image = frames[0].read()
    assert [r["box"] for r in probe.detect(image, "v0.3")] == [
        list(b.bbox) for b in net.detect(image, direct_only=True)]
    assert not Path(config.user_path).exists()


def test_native_splits_and_training_export(tmp_path, isolated):
    profile, frames = isolated
    w, h = frames[0].size
    doc = dict(profile=profile, frames=[])
    path = tmp_path / "annotations.yaml"
    for i, split in enumerate(("train", "val", "test", "train")):
        file = f"frame-{i}.png"
        cv2.imwrite(str(tmp_path / file), np.full((h, w, 3), i, np.uint8))
        obj = dict(species="marker", box=[0, 0, w, h], occluded=False)
        doc["frames"].append(dict(file=file, split=split, session=split, objects=[obj] if i < 3 else []))

    def read():
        path.write_text(yaml.safe_dump(doc))
        return load_frames([path])[1]

    dataset = read()
    out = tmp_path / "training"
    assert yaml.safe_load(prepare(dataset, out).read_text())["names"] == {0: "mob"}
    assert not (out / "images/test").exists()
    assert len(list((out / "images").glob("*/*.png"))) == 3
    label = out / "labels/train" / (dataset[0].digest + ".txt")
    assert list(map(float, label.read_text().split())) == [0, 0.5, 0.5, 1, 1]
    assert (label.parent / (dataset[3].digest + ".txt")).read_text() == ""
    with pytest.raises(FileExistsError):
        prepare(dataset, out)
    with pytest.raises(ValueError, match="Need native"):
        prepare(frames, tmp_path / "invalid")
    doc["frames"][1]["session"] = "train"
    with pytest.raises(ValueError, match="crosses"):
        read()
    doc["frames"][1].update(session="val", file="frame-0.png")
    with pytest.raises(ValueError, match="Duplicate"):
        read()
    doc["frames"][1].update(file="frame-1.png")
    doc["frames"][1]["objects"][0]["box"][2] = w + 1
    with pytest.raises(ValueError, match="annotation"):
        read()


def test_foreign_probe_deduplicates_and_uses_only_configured_folders(tmp_path, isolated):
    settings = config.get("vision.detection.template_benchmark")
    species, directory = next(iter(settings["folders"].items()))
    folder = tmp_path / directory
    folder.mkdir()
    sprite = np.zeros((24, 24, 4), np.uint8)
    sprite[:, :, :3] = settings["background_bgr"]
    sprite[:, :, 3] = 255
    sprite[2:-2, 2:-2, :3] = np.random.default_rng(17).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(folder / name), sprite)
    probe = TemplateProbe(tmp_path, settings, config.get("vision.detection.iou_threshold"))
    assert probe.identity["files"] == 2 and probe.identity["tested_unique"] == 1
    assert probe.detect(cv2.flip(sprite[:, :, :3], 1))[0]["species"] == species
    assert not probe.detect(np.zeros((30, 30, 3), np.uint8))
