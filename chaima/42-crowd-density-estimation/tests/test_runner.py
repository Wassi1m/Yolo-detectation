import csv
import json

from crowd_density.runner import run
from conftest import fake_detector


def test_run_on_a_folder_writes_csv_json_and_annotated(settings):
    res = run(settings, detector=fake_detector(3))
    assert [r["image_name"] for r in res.results] == ["a.jpg", "b.png"]
    assert all(r["count"] == 3 and r["level"] == "MEDIUM" for r in res.results)
    rows = list(csv.DictReader(open(res.csv_path)))
    assert rows[0]["count"] == "3" and rows[0]["level"] == "MEDIUM"
    data = json.load(open(res.json_path))
    assert len(data[0]["people"]) == 3 and "cx" in data[0]["people"][0]
    assert (res.annotated_dir / "a.jpg").exists()


def test_unreadable_image_is_reported_not_fatal(project, settings):
    (project / "data" / "broken.jpg").write_bytes(b"not an image")
    res = run(settings, detector=fake_detector(0))
    assert len(res.results) == 2 and res.errors == ["cannot read broken.jpg"]
