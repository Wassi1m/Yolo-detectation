from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

REQUIRED = ("project", "model", "device", "image_size", "source", "output_dir")


@dataclass(frozen=True)
class Settings:
    project: str
    model: str
    device: str
    image_size: int
    source: str
    output_dir: str
    confidence: float = 0.25
    medium_min: int = 5
    high_min: int = 10
    zone: tuple[float, float, float, float] | None = None
    save_annotated: bool = False
    max_upload_mb: int = 10
    root: Path = Path(".")


def load_settings(path: str | Path) -> Settings:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    allowed = {f.name for f in fields(Settings)} - {"root"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown fields in {path.name}: {sorted(unknown)}")
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise ValueError(f"Missing fields in {path.name}: {missing}")
    if data.get("zone") is not None:
        data["zone"] = tuple(float(v) for v in data["zone"])
    data["device"] = str(data["device"])
    settings = Settings(**data, root=path.parent.parent)
    validate(settings)
    return settings


def validate(s: Settings) -> None:
    if not 0 < s.confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if s.medium_min < 1 or s.high_min < 1:
        raise ValueError("medium_min and high_min must be at least 1")
    if s.medium_min >= s.high_min:
        raise ValueError("medium_min must be smaller than high_min")
    if s.zone is not None:
        if len(s.zone) != 4 or not all(0 <= v <= 1 for v in s.zone):
            raise ValueError("zone must be [x1, y1, x2, y2] with values between 0 and 1")
        if s.zone[0] >= s.zone[2] or s.zone[1] >= s.zone[3]:
            raise ValueError("zone needs x1 < x2 and y1 < y2")
