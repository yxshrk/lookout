"""The map of where people are expected, and what reports, ground cover and photos do to it."""

import numpy as np
import pytest

from lookout.belief import Clue, SearchMap, Sight, spotting_chance
from lookout.scout import CLASSES, UNKNOWN


def clue(report=1, box=(60, 60, 100, 100), likely=True, trust="high", place="barn"):
    return Clue(report, place, box, likely, trust)


def expected(m, box):
    return m.summary(box)["expected"]


def test_everyone_missing_is_somewhere_on_the_map():
    m = SearchMap(200, 100, people=4)
    assert m.weight.sum() == pytest.approx(4)
    m.add_clue(clue())
    assert m.weight.sum() == pytest.approx(4)
    m.add_find(10, 10)
    assert m.weight.sum() == pytest.approx(3)


def test_a_clue_moves_people_by_how_far_it_is_trusted():
    shares = []
    for trust in ("low", "medium", "high"):
        m = SearchMap(200, 100)
        m.add_clue(clue(trust=trust))
        shares.append(expected(m, (60, 60, 100, 100)))
    assert shares[0] < shares[1] < shares[2] and shares[2] > 0.7


def test_dropping_a_report_leaves_no_trace_of_it():
    m = SearchMap(200, 100)
    before = m.weight.copy()
    m.add_clue(clue(report=3))
    m.add_clue(clue(report=3, place="gully", box=(0, 0, 40, 40), likely=False))
    assert m.drop_report(3) == 2 and np.allclose(m.weight, before) and m.drop_report(3) == 0


def test_the_same_report_about_the_same_place_counts_once():
    m, twice = SearchMap(200, 100), SearchMap(200, 100)
    m.add_clue(clue())
    twice.add_clue(clue(trust="low"))
    twice.add_clue(clue())
    assert np.allclose(m.weight, twice.weight)


def test_two_reports_about_one_place_are_about_one_person():
    m = SearchMap(200, 100, people=5)
    m.add_clue(clue(report=1))
    m.add_clue(clue(report=2))
    assert 0.9 < expected(m, (60, 60, 100, 100)) < 1.4


def test_a_find_settles_the_clue_that_led_there_until_it_is_given_again():
    m = SearchMap(400, 400, people=3)
    m.add_clue(clue(place="town", box=(0, 0, 300, 300), report=2))
    m.add_clue(clue())
    m.add_find(80, 80)
    assert m.settled == {(1, "barn")} and expected(m, (60, 60, 100, 100)) < 0.2
    m.add_clue(clue())
    assert not m.settled and expected(m, (60, 60, 100, 100)) > 0.7


def test_unlikely_places_thin_out():
    m = SearchMap(200, 100)
    before = expected(m, (60, 60, 100, 100))
    m.add_clue(clue(likely=False))
    assert expected(m, (60, 60, 100, 100)) == pytest.approx(before * 0.3)


def test_open_water_holds_fewer_people_than_roofs():
    m = SearchMap(200, 100)
    classes = np.full((100, 200), CLASSES.index("water"), np.uint8)
    classes[:, 100:] = CLASSES.index("buildings")
    m.add_cover(100, 50, 200, 100, classes)
    assert expected(m, (100, 0, 200, 100)) > 5 * expected(m, (0, 0, 100, 100))
    assert m.cover_at(150, 50) == "buildings" and m.cover_at(20, 50) == "water"
    assert m.summary((0, 0, 100, 100))["cover"] == {"water": 1.0}


def test_a_picture_that_reaches_past_the_map_says_nothing_about_what_is_there():
    valid = np.ones((20, 40), bool)
    valid[:, 20:] = False
    m = SearchMap(200, 100, valid)
    shown = m.on_map(100, 0, 200, 100, (10, 20))  # the top half lies outside the area, the right half is not mapped
    assert shown[5:, :10].all() and not shown[:5].any() and not shown[:, 10:].any()
    m.add_cover(50, 50, 100, 100, np.full((10, 10), CLASSES.index("trees"), np.uint8))
    m.add_cover(50, 50, 100, 100, np.full((10, 10), UNKNOWN, np.uint8))
    assert m.summary((0, 0, 100, 100))["cover"] == {"trees": 1.0}


def test_a_photo_uses_up_the_chance_there_and_a_repeat_adds_nothing():
    m = SearchMap(200, 100)
    first = m.gain(50, 50, 40, 30, 0.8)
    assert m.added([(50, 50)], 40, 30, 0.8) == pytest.approx(first)
    m.add_look(50, 50, 40, 30, 0.8)
    assert m.gain(50, 50, 40, 30, 0.8) == pytest.approx(0) and 0 < m.gain(50, 50, 40, 30, 0.9) < first / 5
    assert m.searched == pytest.approx(first)


def test_measured_sight_replaces_the_stand_in_and_fades_past_what_was_measured():
    assert Sight().chance(0.06) == spotting_chance(0.06)
    sight = Sight(sees=((0.04, 0.4), (0.08, 0.2)))
    assert [sight.chance(g) for g in (0.02, 0.04, 0.06, 0.08)] == pytest.approx([0.4, 0.4, 0.3, 0.2])
    assert sight.chance(0.16) == pytest.approx(0.05)


def test_many_gains_at_once_match_adding_up_the_cells():
    rng = np.random.default_rng(0)
    m = SearchMap(130, 90)
    for i in range(6):
        x, y = rng.uniform(0, 100), rng.uniform(0, 70)
        m.add_clue(clue(report=i, box=(x, y, x + 30, y + 20), likely=bool(i % 2)))
        m.add_look(y, x / 2, 40, 30, rng.uniform(0, 1))
    centres = rng.uniform(-10, 140, (50, 2))
    by_hand = []
    for x, y in centres:
        inside = (abs(m._x[None, :] - x) < 20) & (abs(m._y[:, None] - y) < 15)
        by_hand.append((m.weight * np.maximum(0.7 - m.seen, 0))[inside].sum())
    assert m.gains(centres, 40, 30, 0.7) == pytest.approx(by_hand)


def test_ground_in_two_photos_counts_once():
    m = SearchMap(200, 100)
    assert m.added([(50, 50), (50, 50)], 40, 30, 0.8) == pytest.approx(m.added([(50, 50)], 40, 30, 0.8))
    assert m.added([(50, 50), (150, 50)], 40, 30, 0.8) == pytest.approx(2 * m.added([(50, 50)], 40, 30, 0.8))


def test_ground_outside_the_map_is_never_searched():
    valid = np.ones((10, 20), bool)
    valid[:, 10:] = False
    m = SearchMap(200, 100, valid)
    assert m.gain(150, 50, 40, 30, 0.8) == 0 and m.gain(50, 50, 40, 30, 0.8) > 0
    with pytest.raises(ValueError):
        SearchMap(200, 100, np.zeros((10, 20), bool))


def test_people_are_easier_to_spot_from_lower():
    chances = [spotting_chance(gsd) for gsd in (0.03, 0.06, 0.12, 0.25)]
    assert chances == sorted(chances, reverse=True) and chances[0] > 0.9 and chances[-1] < 0.2


def test_the_picture_for_the_page_runs_from_0_to_1():
    m = SearchMap(2000, 1000)
    m.add_clue(clue())
    left = m.left(100)
    assert left.shape[1] <= 100 and left.max() == 1 and left.min() >= 0
