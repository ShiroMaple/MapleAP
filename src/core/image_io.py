"""OpenCV image reads that also work in non-ASCII Windows install paths."""
from __future__ import annotations

from os import PathLike
from pathlib import Path

import cv2
import numpy as np


def decode_image(data: bytes, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    # imdecode asserts on an empty array, whereas imread returns None.
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)


def read_image(path: str | PathLike[str], flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Keep imread's flags and missing-file behavior without narrow Windows paths."""
    if str(path).isascii():
        return cv2.imread(str(path), flags)
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return decode_image(data, flags)
