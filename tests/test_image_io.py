"""A Chinese install path must not alter template bytes or their channel layout."""
from hashlib import sha256

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.image_io import read_image
from src.vision.mob_templates import TemplateProbe


def test_windows_unicode_paths_do_not_use_narrow_imread(tmp_path, monkeypatch):
    root = tmp_path / "国服 019"
    path = root / "red_snail" / "蜗牛.png"
    path.parent.mkdir(parents=True)
    sprite = np.zeros((14, 16, 4), np.uint8)
    sprite[:, :] = [0, 255, 0, 0]
    sprite[2:9, 4:11] = [32, 76, 182, 255]
    sprite[3:6, 7:10] = [162, 166, 33, 255]
    data = cv2.imencode(".png", sprite)[1].tobytes()
    path.write_bytes(data)

    def narrow_read(*args):
        raise AssertionError("Non-ASCII paths must be opened by Python")

    monkeypatch.setattr(cv2, "imread", narrow_read)
    assert np.array_equal(read_image(path), sprite[:, :, :3])
    assert np.array_equal(read_image(path, cv2.IMREAD_UNCHANGED), sprite)
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(read_image(str(path), cv2.IMREAD_GRAYSCALE), gray)
    detection = config.profile_data("classic_cn")["vision"]["detection"]
    probe = TemplateProbe(root, detection["template_benchmark"], detection["iou_threshold"])
    assert len(probe.poses) == 2
    entry = f"red_snail/{path.name}:{sha256(data).hexdigest()}\n"
    assert probe.identity["catalog_sha256"] == sha256(entry.encode()).hexdigest()


@pytest.mark.parametrize("content", [None, b"", b"not an image"])
def test_unicode_path_missing_or_invalid(tmp_path, content):
    path = tmp_path / "无效图像.png"
    if content is not None:
        path.write_bytes(content)
    assert read_image(path) is None
