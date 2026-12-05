import pytest

from crowd_density.counting import HIGH, LOW, MEDIUM, build_people, crowd_level, point_in_zone, summarize


@pytest.mark.parametrize("count,expected", [(0, LOW), (4, LOW), (5, MEDIUM), (9, MEDIUM), (10, HIGH), (50, HIGH)])
def test_levels_at_the_limits(count, expected):
    assert crowd_level(count, medium_min=5, high_min=10) == expected


def test_level_rejects_wrong_thresholds():
    with pytest.raises(ValueError):
        crowd_level(3, medium_min=10, high_min=5)


def test_zone_edges_and_none():
    assert point_in_zone(0.5, 0.5, None)
    assert point_in_zone(0.1, 0.1, (0.1, 0.1, 0.9, 0.9))      # exactly on the edge = inside
    assert not point_in_zone(0.05, 0.5, (0.1, 0.1, 0.9, 0.9))


def test_empty_image():
    r = summarize([], [], 640, 480, 5, 10)
    assert r["count"] == 0 and r["level"] == LOW and r["people"] == []


def test_people_sorted_by_confidence_and_centers():
    people = build_people([[0, 0, 10, 20], [100, 100, 140, 200]], [0.4, 0.9], 640, 480)
    assert [p["confidence"] for p in people] == [0.9, 0.4]
    assert (people[0]["cx"], people[0]["cy"]) == (120.0, 150.0)


def test_count_only_inside_zone_but_all_positions_returned():
    boxes = [[10, 10, 30, 50], [300, 300, 340, 400]]       # centers (20,30) and (320,350) in a 400x400 image
    r = summarize(boxes, [0.9, 0.8], 400, 400, 5, 10, zone=(0.5, 0.5, 1.0, 1.0))
    assert r["count"] == 1 and len(r["people"]) == 2
    assert [p["in_zone"] for p in r["people"]] == [False, True]


def test_bad_inputs():
    with pytest.raises(ValueError):
        build_people([[0, 0, 1, 1]], [0.5, 0.6], 640, 480)
    with pytest.raises(ValueError):
        build_people([], [], 0, 480)
