from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import yaml


def n_people(image_path: str) -> int:
    lp = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    return sum(1 for l in open(lp) if l.strip()) if os.path.exists(lp) else 0


def prepare_dataset(dataset_dir: str, oversample: bool = True, min_people: int = 6) -> Path:
    """Write train.txt (crowded images listed twice) and data.yaml. Returns the path of data.yaml."""
    ds = str(dataset_dir)
    if not os.path.exists(f"{ds}/images/train"):
        raise FileNotFoundError(f"{ds}/images/train not found: build the dataset first (scripts/build_dataset.py)")
    lines = []
    for p in sorted(glob.glob(f"{ds}/images/train/*")):
        lines.append(p)
        if oversample and n_people(p) >= min_people:
            lines.append(p)
    Path(f"{ds}/train.txt").write_text("\n".join(lines) + "\n")
    data_yaml = Path(f"{ds}/data.yaml")
    data_yaml.write_text(f"path: {ds}\ntrain: {ds}/train.txt\nval: {ds}/images/val\n"
                         f"test: {ds}/images/test\nnc: 1\nnames: ['person']\n")
    return data_yaml


def train(cfg: dict) -> None:
    from ultralytics import YOLO
    data_yaml = prepare_dataset(cfg["dataset_dir"], cfg.get("oversample", True), cfg.get("oversample_min_people", 6))
    model = YOLO(cfg["pretrained"])
    model.train(data=str(data_yaml), epochs=cfg["epochs"], time=cfg["time"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], device=cfg["device"], workers=cfg["workers"], patience=cfg["patience"],
                optimizer=cfg["optimizer"], lr0=cfg["lr0"], seed=cfg["seed"],
                project=cfg["project"], name=cfg["name"], exist_ok=False, plots=True)
    print(f"TRAINING DONE -> download {cfg['project']}/{cfg['name']}/weights/best.pt NOW (the session erases files)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the person detector.")
    parser.add_argument("--config", default="config/train.yaml")
    args = parser.parse_args()
    train(yaml.safe_load(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
