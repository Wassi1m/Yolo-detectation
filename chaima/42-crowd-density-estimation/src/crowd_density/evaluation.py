from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def read_gt(image_path: str) -> np.ndarray:
    lp = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    rows = [list(map(float, l.split()))[1:5] for l in open(lp) if l.strip()] if os.path.exists(lp) else []
    a = np.array(rows).reshape(-1, 4)  # xc yc w h
    return np.c_[a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(b: np.ndarray, g: np.ndarray) -> np.ndarray:
    found = np.zeros(len(g), bool)
    if len(g) and len(b):
        M = iou(b, g)
        for k in range(len(b)):
            m = M[k].copy(); m[found] = -1
            j = m.argmax()
            if m[j] >= 0.5:
                found[j] = True
    return found


def predict_split(weights: str, dataset_dir: str, split: str = "test", imgsz: int = 640,
                  conf: float = 0.25, chunk: int = 16):
    import pandas as pd
    from ultralytics import YOLO
    files = sorted(glob.glob(f"{dataset_dir}/images/{split}/*"))
    model = YOLO(weights); img, box = [], []
    for i in range(0, len(files), chunk):  
        part = files[i:i + chunk]
        for p, r in zip(part, model.predict(part, conf=conf, imgsz=imgsz, verbose=False)):
            g = read_gt(p); c = r.boxes.conf.cpu().numpy()
            b = r.boxes.xyxyn.cpu().numpy()[np.argsort(-c)]
            f = match(b, g); tp = int(f.sum())
            img.append(dict(name=os.path.basename(p), n_gt=len(g), n_pred=len(b), tp=tp, fp=len(b) - tp, fn=len(g) - tp))
            for k in range(len(g)):
                box.append(dict(name=os.path.basename(p), found=bool(f[k]), h=g[k, 3] - g[k, 1], crowd=len(g)))
    return pd.DataFrame(img), pd.DataFrame(box)


def compute_metrics(img, box) -> dict:
    TP, FP, FN = int(img.tp.sum()), int(img.fp.sum()), int(img.fn.sum())
    d = img.n_pred - img.n_gt
    empty = img[img.n_gt == 0]
    out = {
        "images": len(img), "TP": TP, "FP": FP, "FN": FN,
        "detection_accuracy": TP / (TP + FP + FN) if TP + FP + FN else None,
        "recall": TP / (TP + FN) if TP + FN else None,
        "precision": TP / (TP + FP) if TP + FP else None,
        "predicted": int(img.n_pred.sum()), "real": int(img.n_gt.sum()),
        "exact": float((d == 0).mean()), "within_1": float((d.abs() <= 1).mean()), "mae": float(d.abs().mean()),
        "empty_images": len(empty),
        "false_alarms": int((empty.n_pred > 0).sum()),
        "specificity": float((empty.n_pred == 0).mean()) if len(empty) else None,
    }
    if len(box):
        out["recall_small"] = float(box[box.h < 0.10].found.mean())
        out["recall_medium"] = float(box[(box.h >= 0.10) & (box.h < 0.25)].found.mean())
        out["recall_large"] = float(box[box.h >= 0.25].found.mean())
        for name, lo, hi in (("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 999)):
            out[f"recall_crowd_{name}"] = float(box[(box.crowd >= lo) & (box.crowd <= hi)].found.mean())
    return out


def format_metrics(m: dict, title: str = "") -> str:
    lines = [f"--- {title} ({m['images']} images)",
             f"detection accuracy {m['detection_accuracy']:.1%} | TP {m['TP']} FP {m['FP']} FN {m['FN']} | "
             f"recall {m['recall']:.3f} | precision {m['precision']:.3f}",
             f"predicted {m['predicted']} vs real {m['real']} | exact {m['exact']:.1%} | "
             f"within +-1 {m['within_1']:.1%} | MAE {m['mae']:.2f}"]
    if m["specificity"] is not None:
        lines.append(f"empty images left empty (specificity): {m['specificity']:.1%} "
                     f"({m['false_alarms']} false alarms of {m['empty_images']})")
    if "recall_small" in m:
        lines.append(f"recall small/medium/large: {m['recall_small']:.2f} / {m['recall_medium']:.2f} / {m['recall_large']:.2f}")
        lines.append("recall by crowd: " + " | ".join(f"{k[len('recall_crowd_'):]}: {v:.2f}" for k, v in m.items() if k.startswith("recall_crowd_")))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a weights file on val or test.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset", required=True, help="folder with images/ and labels/")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    img, box = predict_split(args.weights, args.dataset, args.split, args.imgsz, args.conf)
    print(format_metrics(compute_metrics(img, box), f"{args.split} | imgsz {args.imgsz} | conf {args.conf}"))


if __name__ == "__main__":
    main()
