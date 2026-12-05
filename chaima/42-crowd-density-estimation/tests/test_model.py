import pytest

from crowd_density.model import find_models_dir, resolve_weights


def test_weights_found_in_shared_models_folder_above_the_project(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    project = tmp_path / "repo" / "chaima" / "42-crowd-density-estimation"
    (project / "config").mkdir(parents=True)
    (project / "config" / "baseline.yaml").write_text(
        "project: t\nmodel: person.pt\ndevice: cpu\nimage_size: 640\nsource: d\noutput_dir: o\n")
    (tmp_path / "repo" / "models").mkdir()
    (tmp_path / "repo" / "models" / "person.pt").write_bytes(b"w")
    from crowd_density.config import load_settings
    s = load_settings(project / "config" / "baseline.yaml")
    assert find_models_dir(s.root) == tmp_path / "repo" / "models"
    assert resolve_weights(s) == tmp_path / "repo" / "models" / "person.pt"


def test_missing_weights_gives_a_clear_error(settings, monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="fake.pt"):
        resolve_weights(settings)


def test_env_var_wins(settings, tmp_path, monkeypatch):
    (tmp_path / "w").mkdir(); (tmp_path / "w" / "fake.pt").write_bytes(b"w")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "w"))
    assert resolve_weights(settings) == tmp_path / "w" / "fake.pt"
