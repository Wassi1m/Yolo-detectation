import numpy as np
import pandas as pd

from crowd_density.evaluation import compute_metrics, iou, match, read_gt


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 1, 1.0]])
    assert iou(a, a)[0, 0] > 0.999
    assert iou(a, np.array([[2, 2, 3, 3.0]]))[0, 0] == 0


def test_match_each_real_box_only_once():
    g = np.array([[0, 0, 1, 1.0]])
    b = np.array([[0, 0, 1, 1.0], [0, 0, 1, 1.0]])         # two predictions on the same person
    assert match(b, g).tolist() == [True]                  # one TP, the 2nd one will be a FP


def test_read_gt(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True); (tmp_path / "labels" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    g = read_gt(str(tmp_path / "images" / "val" / "a.jpg"))
    assert np.allclose(g, [[0.4, 0.3, 0.6, 0.7]])
    assert read_gt(str(tmp_path / "images" / "val" / "none.jpg")).shape == (0, 4)


def test_compute_metrics_small_example():
    img = pd.DataFrame([dict(name="1", n_gt=2, n_pred=2, tp=2, fp=0, fn=0),
                        dict(name="2", n_gt=2, n_pred=3, tp=1, fp=2, fn=1),
                        dict(name="3", n_gt=0, n_pred=1, tp=0, fp=1, fn=0),
                        dict(name="4", n_gt=0, n_pred=0, tp=0, fp=0, fn=0)])
    box = pd.DataFrame([dict(name="1", found=True, h=0.3, crowd=2), dict(name="1", found=True, h=0.05, crowd=2),
                        dict(name="2", found=True, h=0.15, crowd=2), dict(name="2", found=False, h=0.3, crowd=2)])
    m = compute_metrics(img, box)
    assert (m["TP"], m["FP"], m["FN"]) == (3, 3, 1)
    assert abs(m["detection_accuracy"] - 3 / 7) < 1e-9
    assert m["specificity"] == 0.5 and m["false_alarms"] == 1 and m["empty_images"] == 2
    assert m["predicted"] == 6 and m["real"] == 4
    assert m["recall_small"] == 1.0 and m["recall_large"] == 0.5
