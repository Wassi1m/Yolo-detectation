
from __future__ import annotations

import numpy as np

LOW, MEDIUM, HIGH = "LOW", "MEDIUM", "HIGH"


def crowd_level(count: int, medium_min: int, high_min: int) -> str:
    if medium_min > high_min:
        raise ValueError("medium_min must not be larger than high_min")
    if count >= high_min:
        return HIGH
    if count >= medium_min:
        return MEDIUM
    return LOW


def point_in_zone(cx: float, cy: float, zone) -> bool:
    if zone is None:
        return True
    x1, y1, x2, y2 = zone
    return x1 <= cx <= x2 and y1 <= cy <= y2


def build_people(boxes, confs, width: int, height: int, zone=None) -> list[dict]:
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    confs = np.asarray(confs, dtype=float).reshape(-1)
    if len(boxes) != len(confs):
        raise ValueError("boxes and confs must have the same length")
    people = []
    for k in np.argsort(-confs, kind="stable"):
        x1, y1, x2, y2 = boxes[k]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        people.append({
            "x1": round(float(x1), 1), "y1": round(float(y1), 1),
            "x2": round(float(x2), 1), "y2": round(float(y2), 1),
            "cx": round(float(cx), 1), "cy": round(float(cy), 1),
            "confidence": round(float(confs[k]), 3),
            "in_zone": point_in_zone(cx / width, cy / height, zone),
        })
    return people


def summarize(boxes, confs, width: int, height: int,
              medium_min: int, high_min: int, zone=None) -> dict:
    people = build_people(boxes, confs, width, height, zone)
    count = sum(1 for p in people if p["in_zone"])
    return {
        "image": {"width": int(width), "height": int(height)},
        "count": count,
        "level": crowd_level(count, medium_min, high_min),
        "thresholds": {"medium_min": medium_min, "high_min": high_min},
        "zone": list(zone) if zone is not None else None,
        "people": people,
    }
