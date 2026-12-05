from pathlib import Path

import cv2
import numpy as np
import pytest

from crowd_density.config import load_settings


@pytest.fixture
def project(tmp_path):
    """A small project folder with a config and a few synthetic images (no model needed)."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "baseline.yaml").write_text(
        "project: test\nmodel: fake.pt\ndevice: cpu\nimage_size: 640\nsource: data\n"
        "output_dir: outputs/t\nmedium_min: 2\nhigh_min: 4\nsave_annotated: true\n")
    (tmp_path / "data").mkdir()
    for name in ("a.jpg", "b.png"):
        cv2.imwrite(str(tmp_path / "data" / name), np.full((200, 400, 3), 128, np.uint8))
    return tmp_path


@pytest.fixture
def settings(project):
    return load_settings(project / "config" / "baseline.yaml")


def fake_detector(n):
    """Detector that always finds n people side by side (boxes 20x60 px)."""
    def detect(image):
        boxes = np.array([[10 + 30 * i, 20, 30 + 30 * i, 80] for i in range(n)], float).reshape(-1, 4)
        confs = np.linspace(0.9, 0.5, n) if n else np.zeros(0)
        return boxes, confs
    return detect
