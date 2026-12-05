from crowd_density.train import n_people, prepare_dataset


def _make(tmp_path, counts):
    (tmp_path / "images" / "train").mkdir(parents=True); (tmp_path / "labels" / "train").mkdir(parents=True)
    for name, n in counts.items():
        (tmp_path / "images" / "train" / f"{name}.jpg").write_bytes(b"x")
        (tmp_path / "labels" / "train" / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n" * n)


def test_crowded_images_are_listed_twice(tmp_path):
    _make(tmp_path, {"empty": 0, "few": 3, "crowd": 6})
    data_yaml = prepare_dataset(str(tmp_path))
    lines = (tmp_path / "train.txt").read_text().split()
    assert len(lines) == 4 and sum(l.endswith("crowd.jpg") for l in lines) == 2
    assert "names: ['person']" in data_yaml.read_text()


def test_no_oversampling_when_off(tmp_path):
    _make(tmp_path, {"crowd": 8})
    prepare_dataset(str(tmp_path), oversample=False)
    assert len((tmp_path / "train.txt").read_text().split()) == 1


def test_n_people_missing_label(tmp_path):
    assert n_people(str(tmp_path / "images" / "x.jpg")) == 0
