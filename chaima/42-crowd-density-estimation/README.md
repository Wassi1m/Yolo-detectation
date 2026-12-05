# Crowd density estimation (person detection)

Sends back, for an image: the **number of people**, their **positions** (boxes) and a
**LOW / MEDIUM / HIGH** crowd level. The model (YOLO26s, one class: person) only detects people;
the level is computed afterwards from two configurable thresholds.

## Setup

```bash
git clone <repo> && cd chaima/42-crowd-density-estimation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Put the weights file (`best.pt` of the run `v6_640`) in the shared **`models/`** folder at the root of the repo,
named `person_yolo26s_v6.pt` (the name written in `config/baseline.yaml`). The folder is found automatically by
going up from the project, or with the variable `MODELS_DIR`. Weights are not versioned (`*.pt` is gitignored).
Put one small test image in `data/sample.jpg` (a 640x640 image from the test set is fine).

## Run

```bash
# 1. command line: image or folder -> outputs/baseline/detections.csv + detections.json
crowd-density --config config/baseline.yaml --source data/sample.jpg

# 2. API
crowd-density-api --config config/baseline.yaml --port 8000
curl -F "file=@data/sample.jpg" http://localhost:8000/detect
```

Nothing is displayed on screen (headless): everything is written to `output_dir`.
Interactive docs of the API: `http://localhost:8000/docs`.

### API answer (`POST /detect`, form field `file`)

```json
{
  "image": {"width": 640, "height": 480},
  "count": 7,
  "level": "MEDIUM",
  "thresholds": {"medium_min": 5, "high_min": 10},
  "zone": null,
  "people": [
    {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 80.0, "cx": 20.0, "cy": 50.0, "confidence": 0.9, "in_zone": true}
  ]
}
```

Positions are in pixels of the sent image. `GET /health` shows the model and the thresholds in use.
Errors: 400 (empty file or not an image), 413 (image too big), 422 (no file sent).

## Config (`config/baseline.yaml`), field by field

| Field | Meaning |
|---|---|
| `project` | project name |
| `model` | weights file name, looked up in the shared `models/` folder |
| `device` | `cpu` or `cuda:0` |
| `image_size` | inference size; must equal the training size (640) |
| `source` | default image or folder for the command line |
| `output_dir` | where `detections.csv`, `detections.json` (and `annotated/`) are written |
| `confidence` | minimum confidence of a detection (0.25, chosen on validation) |
| `medium_min` | from this number of people the level is MEDIUM (below: LOW) |
| `high_min` | from this number of people the level is HIGH |
| `zone` | `null` = whole image, or `[x1, y1, x2, y2]` between 0 and 1: only people whose center is inside are counted (all positions are still returned, with `in_zone`) |
| `save_annotated` | also save the images with the boxes drawn |
| `max_upload_mb` | API: biggest image accepted |

`medium_min` and `high_min` are placeholders until the manager gives the real values.

## Files

| File | Role |
|---|---|
| `src/crowd_density/config.py` | `Settings` dataclass + `load_settings(path)` (checks the values) |
| `src/crowd_density/model.py` | the only place where the model is loaded and called |
| `src/crowd_density/counting.py` | pure logic: level, zone, positions, full answer (tested) |
| `src/crowd_density/runner.py` | `run(settings, source)` (importable) + command line |
| `src/crowd_density/api.py` | FastAPI app (`create_app`) + `crowd-density-api` command |
| `src/crowd_density/evaluation.py` | metrics of the report on val/test |
| `src/crowd_density/train.py` | training with `config/train.yaml` |
| `scripts/build_dataset.py` | dataset v6 + figures, exported from the Kaggle notebook (Kaggle only) |
| `model_card.yaml` | identity card and test metrics of the model |

## Tests and evaluation

```bash
pytest                                  
python -m crowd_density.evaluation --weights models/person_yolo26s_v6.pt --dataset <dataset_final> --split test
```

## Model

YOLO26s, 640x640, trained on dataset v6 (9,100 images: 7,500 train, 800 validation, 800 test; 34,318 person boxes).
On the test set at confidence 0.25: mAP50 0.843, mAP50-95 0.519, 
count within +-1 person on 83.0% of the images.
