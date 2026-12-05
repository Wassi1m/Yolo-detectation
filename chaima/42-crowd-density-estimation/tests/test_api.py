import cv2
import numpy as np
from fastapi.testclient import TestClient

from crowd_density.api import create_app
from conftest import fake_detector


def _png(w=400, h=200):
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 128, np.uint8))
    return buf.tobytes()


def client(settings, n=6):
    return TestClient(create_app(settings, detector=fake_detector(n)))


def test_health_shows_thresholds(settings):
    r = client(settings).get("/health")
    assert r.status_code == 200 and r.json()["medium_min"] == 2 and r.json()["high_min"] == 4


def test_detect_returns_count_level_positions(settings):
    r = client(settings, n=6).post("/detect", files={"file": ("x.png", _png(), "image/png")})
    body = r.json()
    assert r.status_code == 200
    assert body["count"] == 6 and body["level"] == "HIGH"
    assert body["image"] == {"width": 400, "height": 200}
    assert len(body["people"]) == 6 and {"x1", "y1", "x2", "y2", "cx", "cy", "confidence"} <= set(body["people"][0])


def test_detect_no_people_is_low(settings):
    r = client(settings, n=0).post("/detect", files={"file": ("x.png", _png(), "image/png")})
    assert r.json()["count"] == 0 and r.json()["level"] == "LOW"


def test_detect_rejects_bad_files(settings):
    c = client(settings)
    assert c.post("/detect", files={"file": ("x.png", b"", "image/png")}).status_code == 400
    assert c.post("/detect", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert c.post("/detect").status_code == 422
