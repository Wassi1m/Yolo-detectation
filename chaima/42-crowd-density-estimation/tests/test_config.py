import pytest

from crowd_density.config import load_settings


def test_loads_and_resolves_root(project, settings):
    assert settings.medium_min == 2 and settings.high_min == 4
    assert settings.root == project.resolve()


def test_frozen(settings):
    with pytest.raises(Exception):
        settings.medium_min = 99


def _write(project, extra):
    p = project / "config" / "bad.yaml"
    p.write_text("project: t\nmodel: m.pt\ndevice: cpu\nimage_size: 640\nsource: d\noutput_dir: o\n" + extra)
    return p


def test_unknown_field_is_an_error(project):
    with pytest.raises(ValueError, match="Unknown"):
        load_settings(_write(project, "medum_min: 3\n"))


def test_thresholds_must_be_ordered(project):
    with pytest.raises(ValueError):
        load_settings(_write(project, "medium_min: 10\nhigh_min: 5\n"))


def test_zone_validation(project):
    with pytest.raises(ValueError):
        load_settings(_write(project, "zone: [0.5, 0.5, 0.2, 0.9]\n"))
    s = load_settings(_write(project, "zone: [0.1, 0.2, 0.9, 0.95]\n"))
    assert s.zone == (0.1, 0.2, 0.9, 0.95)
