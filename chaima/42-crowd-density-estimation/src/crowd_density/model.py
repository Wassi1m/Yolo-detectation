from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import Settings


def find_models_dir(root: Path) -> Path | None:
    env = os.environ.get("MODELS_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    for parent in [root, *root.parents]:
        if (parent / "models").is_dir():
            return parent / "models"
    return None


def resolve_weights(settings: Settings) -> Path:
    name = Path(settings.model)
    candidates = []
    if name.is_absolute():
        candidates.append(name)
    models_dir = find_models_dir(settings.root)
    if models_dir:
        candidates.append(models_dir / name)
    candidates.append(settings.root / name)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Weights '{settings.model}' not found. Put the file in the shared models/ folder "
        f"(or set MODELS_DIR). Looked in: {[str(c) for c in candidates]}"
    )


def load_model(settings: Settings):
    from ultralytics import YOLO  
    return YOLO(str(resolve_weights(settings)))


def predict_people(model, image_bgr: np.ndarray, settings: Settings):
    """Run the model on one image (BGR numpy array). Returns (boxes xyxy in pixels, confidences)."""
    result = model.predict(image_bgr, conf=settings.confidence, imgsz=settings.image_size,
                           device=settings.device, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy().reshape(-1, 4)
    confs = result.boxes.conf.cpu().numpy().reshape(-1)
    return boxes, confs
