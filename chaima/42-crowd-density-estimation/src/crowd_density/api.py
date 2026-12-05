"""HTTP API: send an image, get the number of people, their positions and the crowd level."""
from __future__ import annotations

import argparse
import os
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from .config import Settings, load_settings
from .counting import summarize


def create_app(settings: Settings | None = None, detector=None) -> FastAPI:
    """`detector(image_bgr) -> (boxes, confs)` can be given for tests; otherwise the model is
    loaded once, at startup."""
    if settings is None:
        settings = load_settings(os.environ.get("CROWD_DENSITY_CONFIG", "config/baseline.yaml"))
    lock = threading.Lock() 

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.detector is None:
            from .model import load_model, predict_people
            model = load_model(settings)
            app.state.detector = lambda img: predict_people(model, img, settings)
        yield

    app = FastAPI(title="Crowd density API", version="0.1.0", lifespan=lifespan)
    app.state.detector = detector

    @app.get("/health")
    def health():
        return {"status": "ok", "model": settings.model, "confidence": settings.confidence,
                "medium_min": settings.medium_min, "high_min": settings.high_min, "zone": settings.zone}

    @app.post("/detect")
    def detect(file: UploadFile = File(...)):
        data = file.file.read()
        if not data:
            raise HTTPException(400, "Empty file.")
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Image larger than {settings.max_upload_mb} MB.")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(400, "The file is not a valid image.")
        if app.state.detector is None:
            raise HTTPException(503, "Model not loaded yet.")
        h, w = image.shape[:2]
        with lock:
            boxes, confs = app.state.detector(image)
        return summarize(boxes, confs, w, h, settings.medium_min, settings.high_min, settings.zone)

    return app


def main() -> None:
    import uvicorn
    parser = argparse.ArgumentParser(description="Start the crowd density API.")
    parser.add_argument("--config", default="config/baseline.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(load_settings(args.config)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
