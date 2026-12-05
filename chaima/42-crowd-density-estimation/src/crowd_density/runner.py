from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .config import Settings, load_settings
from .counting import summarize

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class RunResult:
    results: list[dict] = field(default_factory=list)   # one dict per image (see counting.summarize)
    errors: list[str] = field(default_factory=list)     # images that could not be read
    csv_path: Path | None = None
    json_path: Path | None = None
    annotated_dir: Path | None = None


def list_images(source: Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"Source not found: {source}")


def draw(image, result: dict):
    """Boxes in green + 'count | LEVEL' in the corner (only for human review)."""
    out = image.copy()
    for p in result["people"]:
        color = (0, 200, 0) if p["in_zone"] else (160, 160, 160)
        cv2.rectangle(out, (int(p["x1"]), int(p["y1"])), (int(p["x2"]), int(p["y2"])), color, 2)
    cv2.putText(out, f"{result['count']} | {result['level']}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return out


def run(settings: Settings, source: Path | None = None, detector=None) -> RunResult:
    """Full pipeline. `detector(image_bgr) -> (boxes, confs)` can be given (tests, or a model
    already loaded by a bigger program); otherwise the model of the settings is loaded."""
    if detector is None:
        from .model import load_model, predict_people
        model = load_model(settings)
        detector = lambda img: predict_people(model, img, settings)  # noqa: E731
    source = Path(source) if source is not None else settings.root / settings.source
    out_dir = settings.root / settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = out_dir / "annotated" if settings.save_annotated else None
    if annotated_dir:
        annotated_dir.mkdir(exist_ok=True)

    result = RunResult(annotated_dir=annotated_dir)
    for path in list_images(source):
        image = cv2.imread(str(path))
        if image is None:
            result.errors.append(f"cannot read {path.name}")
            continue
        h, w = image.shape[:2]
        boxes, confs = detector(image)
        item = {"image_name": path.name,
                **summarize(boxes, confs, w, h, settings.medium_min, settings.high_min, settings.zone)}
        result.results.append(item)
        if annotated_dir:
            cv2.imwrite(str(annotated_dir / path.name), draw(image, item))

    result.json_path = out_dir / "detections.json"
    result.json_path.write_text(json.dumps(result.results, indent=2), encoding="utf-8")
    result.csv_path = out_dir / "detections.csv"
    with open(result.csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "width", "height", "count", "level"])
        for r in result.results:
            writer.writerow([r["image_name"], r["image"]["width"], r["image"]["height"], r["count"], r["level"]])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Count people in an image or a folder of images.")
    parser.add_argument("--config", default="config/baseline.yaml")
    parser.add_argument("--source", default=None, help="image or folder (default: 'source' of the config)")
    args = parser.parse_args()
    settings = load_settings(args.config)
    res = run(settings, Path(args.source) if args.source else None)
    for r in res.results:
        print(f"{r['image_name']}: {r['count']} people -> {r['level']}")
    for e in res.errors:
        print("WARNING:", e)
    print(f"Saved: {res.csv_path} and {res.json_path}")


if __name__ == "__main__":
    main()
