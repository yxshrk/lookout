"""The map of where people are expected, and what targets, ground cover and photos do to it."""

import numpy as np
import pytest

from lookout.search.belief import Group, SearchMap
from lookout.vision.scout import CLASSES, UNKNOWN
from lookout.vision.sight import Sight, spotting_chance

BARN, MILL = (60, 60, 100, 100), (140, 10, 180, 50)


def expected(m, box):
    return m.summary(box)["expected"]


def one(*targets, how_many=1, seen=0.0):
    return [Group("guard", how_many, tuple(targets), seen)]


def test_everyone_missing_is_somewhere_on_the_map():
    m = SearchMap(200, 100, people=4)
    assert m.weight.sum() == pytest.approx(4)
    m.set_search([Group("brothers", 2, ((BARN, "likely"),)), Group("others", 1)])
    assert m.weight.sum() == pytest.approx(3)  # the fourth is safe, and has left the search
    assert m.layer("brothers").sum() == pytest.approx(1)


def test_a_report_moves_a_person_by_how_much_it_says():
    m = SearchMap(200, 100)
    everywhere = expected(m, BARN)
    shares = {}
    for strength in ("possible", "likely"):
        m.set_search(one((BARN, strength)))
        shares[strength] = m.share("guard", BARN)
    assert shares["possible"] == pytest.approx(0.4 + 0.6 * everywhere) and shares["likely"] == pytest.approx(
        0.7 + 0.3 * everywhere
    )


def test_taking_the_target_away_leaves_no_trace_of_it():
    m = SearchMap(200, 100)
    before = m.weight.copy()
    m.set_search(one((BARN, "likely")))
    assert not np.allclose(m.weight, before)
    m.set_search(one())
    assert np.allclose(m.weight, before)


def test_reports_that_agree_multiply_their_doubts():
    m = SearchMap(2000, 1000)
    m.set_search(one((BARN, "likely"), (BARN, "likely")))
    assert m.share("guard", BARN) == pytest.approx(0.91, abs=0.005)
    m.set_search(one((BARN, "likely"), (BARN, "possible")))
    assert m.share("guard", BARN) == pytest.approx(0.82, abs=0.005)


def test_reports_that_differ_cannot_all_be_right():
    m = SearchMap(2000, 1000)
    m.set_search(one((BARN, "likely"), (MILL, "likely")))
    assert m.share("guard", BARN) == pytest.approx(7 / 17, abs=0.005) and m.share("guard", MILL) == pytest.approx(
        7 / 17, abs=0.005
    )
    m.set_search(one((BARN, "likely"), (MILL, "possible")))
    assert m.share("guard", BARN) == pytest.approx(0.583, abs=0.005) and m.share("guard", MILL) == pytest.approx(
        0.167, abs=0.005
    )


def test_each_group_has_a_layer_of_its_own():
    m = SearchMap(2000, 1000)
    m.set_search(
        [Group("brothers", 2, ((BARN, "likely"),)), Group("couple", 2, ((MILL, "likely"),)), Group("others", 1)]
    )
    assert m.share("brothers", MILL) < 0.01 and m.share("couple", BARN) < 0.01
    assert expected(m, BARN) == pytest.approx(1.4, abs=0.02) and expected(m, MILL) == pytest.approx(1.4, abs=0.02)
    m.set_search([Group("couple", 2, ((MILL, "likely"),)), Group("others", 1)])  # the brothers are safe
    assert expected(m, BARN) < 0.02 and expected(m, MILL) == pytest.approx(1.4, abs=0.02)


def test_a_cleared_place_keeps_a_tenth_for_everyone():
    m = SearchMap(2000, 1000, people=3)
    before = expected(m, BARN)
    m.set_search([Group("others", 3)], cleared=(BARN,))
    assert expected(m, BARN) == pytest.approx(before / 10, rel=0.02) and m.weight.sum() == pytest.approx(3)
    m.set_search(one((BARN, "likely")), cleared=(BARN,))
    assert m.share("guard", BARN) < 0.2


def test_somebody_probably_seen_already_counts_for_less():
    m = SearchMap(200, 100)
    m.set_search(one((BARN, "likely"), how_many=2, seen=0.6))
    assert m.weight.sum() == pytest.approx(0.8)


def test_open_water_holds_fewer_people_than_roofs():
    m = SearchMap(200, 100)
    classes = np.full((100, 200), CLASSES.index("water"), np.uint8)
    classes[:, 100:] = CLASSES.index("buildings")
    m.add_cover(100, 50, 200, 100, classes)
    assert expected(m, (100, 0, 200, 100)) > 5 * expected(m, (0, 0, 100, 100))
    assert m.summary((0, 0, 100, 100))["cover"] == {"water": 1.0}
    assert m.summary((100, 0, 200, 100))["cover"] == {"buildings": 1.0}


def half_flooded() -> SearchMap:
    """The barn stands half in the water."""
    m = SearchMap(200, 100)
    classes = np.full((100, 200), CLASSES.index("buildings"), np.uint8)
    classes[:, :80] = CLASSES.index("water")
    m.add_cover(100, 50, 200, 100, classes)
    return m


def test_setting_the_ground_reading_aside_spreads_a_person_evenly_inside_that_place_and_nowhere_else():
    m, wet, dry, elsewhere = half_flooded(), (60, 60, 80, 100), (80, 60, 100, 100), (0, 0, 60, 100)
    m.set_search(one((BARN, "likely"), (MILL, "possible")))
    trusted = {box: m.share("guard", box) for box in (BARN, MILL, wet, dry, elsewhere)}
    assert trusted[dry] > 5 * trusted[wet]
    m.set_search([Group("guard", 1, ((BARN, "likely"), (MILL, "possible")), any_ground=(BARN,)), Group("others", 1)])
    assert m.share("guard", wet) == pytest.approx(m.share("guard", dry), rel=0.05)
    for box in (BARN, MILL, elsewhere):  # how likely the place is has not changed, only where in it to look
        assert m.share("guard", box) == pytest.approx(trusted[box])
    assert m.share("others", (80, 60, 100, 100)) > 5 * m.share("others", wet)  # nor has it for anybody else


def test_how_much_of_each_kind_of_ground_has_been_photographed():
    m = half_flooded()
    assert m.photographed(BARN) == {"water": (32, 0), "buildings": (32, 0)}
    m.add_look(90, 80, 20, 20, 0.36)
    m.add_look(90, 80, 20, 20, 0.36)  # the same ground again
    assert m.photographed(BARN) == {"water": (32, 0), "buildings": (32, 16)}


def test_a_picture_that_reaches_past_the_map_says_nothing_about_what_is_there():
    valid = np.ones((20, 40), bool)
    valid[:, 20:] = False
    m = SearchMap(200, 100, valid)
    shown = m.on_map(100, 0, 200, 100, (10, 20))  # the top half lies outside the area, the right half is not mapped
    assert shown[5:, :10].all() and not shown[:5].any() and not shown[:, 10:].any()
    m.add_cover(50, 50, 100, 100, np.full((10, 10), CLASSES.index("trees"), np.uint8))
    m.add_cover(50, 50, 100, 100, np.full((10, 10), UNKNOWN, np.uint8))
    assert m.summary((0, 0, 100, 100))["cover"] == {"trees": 1.0}


def test_a_second_look_adds_a_little_as_measured_and_a_fifth_nothing():
    m = SearchMap(200, 100)
    first = m.gains([(50, 50)], 40, 30, 0.21)[0]
    assert m.added([(50, 50)], 40, 30, 0.21) == pytest.approx(first)
    seen = []
    for _ in range(5):
        m.add_look(50, 50, 40, 30, 0.21)
        seen.append(float(m.seen.max()))
    assert seen == pytest.approx([0.21, 0.2625, 0.2919, 0.3129, 0.3129])  # measured: 21%, 27%, 30% and 32% after 1 to 4
    assert m.gains([(50, 50)], 40, 30, 0.21)[0] == pytest.approx(0) and m.looks_at(50, 50) == 5
    assert (m.weight * m.seen).sum() / m.weight.sum() == pytest.approx(first / 0.21 * 0.3129)


def test_looking_again_never_counts_for_more_than_a_fresh_try():
    m = SearchMap(200, 100)
    for _ in range(4):
        m.add_look(50, 50, 40, 30, 0.99)
    assert 0.99 <= m.seen.max() <= 1


def test_measured_sight_replaces_the_stand_in_and_fades_past_what_was_measured():
    assert Sight().chance(0.06) == spotting_chance(0.06)
    sight = Sight(sees=((0.04, 0.4), (0.08, 0.2)))
    assert [sight.chance(g) for g in (0.02, 0.04, 0.06, 0.08)] == pytest.approx([0.4, 0.4, 0.3, 0.2])
    assert sight.chance(0.16) == pytest.approx(0.05)


def test_many_gains_at_once_match_adding_up_the_cells():
    rng = np.random.default_rng(0)
    m = SearchMap(130, 90)
    groups = []
    for i in range(6):
        x, y = rng.uniform(0, 100), rng.uniform(0, 70)
        groups.append(Group(f"person {i}", 1, (((x, y, x + 30, y + 20), "likely" if i % 2 else "possible"),)))
        m.add_look(y, x / 2, 40, 30, rng.uniform(0, 1))
    m.set_search(groups)
    centres = rng.uniform(-10, 140, (50, 2))
    by_hand = []
    for x, y in centres:
        inside = (abs(m.x[None, :] - x) < 20) & (abs(m.y[:, None] - y) < 15)
        by_hand.append((m.weight * m.more(0.7))[inside].sum())
    assert m.gains(centres, 40, 30, 0.7) == pytest.approx(by_hand)


def test_ground_in_two_photos_counts_once():
    m = SearchMap(200, 100)
    assert m.added([(50, 50), (50, 50)], 40, 30, 0.8) == pytest.approx(m.added([(50, 50)], 40, 30, 0.8))
    assert m.added([(50, 50), (150, 50)], 40, 30, 0.8) == pytest.approx(2 * m.added([(50, 50)], 40, 30, 0.8))


def test_ground_outside_the_map_is_never_searched():
    valid = np.ones((10, 20), bool)
    valid[:, 10:] = False
    m = SearchMap(200, 100, valid)
    beside, over = m.gains([(150, 50), (50, 50)], 40, 30, 0.8)
    assert beside == 0 and over > 0
    with pytest.raises(ValueError):
        SearchMap(200, 100, np.zeros((10, 20), bool))


def test_people_are_easier_to_spot_from_lower():
    chances = [spotting_chance(gsd) for gsd in (0.03, 0.06, 0.12, 0.25)]
    assert chances == sorted(chances, reverse=True) and chances[0] > 0.9 and chances[-1] < 0.2


def test_the_picture_for_the_page_runs_from_0_to_1():
    m = SearchMap(2000, 1000)
    m.set_search(one((BARN, "likely")))
    left = m.left(100)
    assert left.shape[1] <= 100 and left.max() == 1 and left.min() >= 0


def test_a_part_named_by_a_report_gets_most_of_its_share_and_the_rest_of_the_place_keeps_some():
    west, east = (60, 60, 80, 100), (80, 60, 100, 100)
    m = SearchMap(200, 120)
    m.set_search(one())
    background = m.share("guard", BARN) / (1 + 0.7 / 0.3)  # what "somewhere else" leaves in the barn beside the report
    m.set_search(one((BARN, "likely")))
    whole = m.share("guard", BARN)
    assert m.share("guard", west) == pytest.approx(m.share("guard", east))
    m.set_search(one((BARN, "likely", west)))
    assert m.share("guard", BARN) == pytest.approx(whole)  # where in the place, not how likely the place
    report = whole - background
    assert m.share("guard", west) == pytest.approx(background / 2 + 0.8 * report)
    assert m.share("guard", east) == pytest.approx(background / 2 + 0.2 * report)


def test_reports_that_point_at_different_parts_share_the_place_by_how_strongly_they_say_so():
    west, east = (60, 60, 80, 100), (80, 60, 100, 100)
    m = SearchMap(200, 120)
    m.set_search(one())
    background = m.share("guard", BARN) / (1 + (1 - 0.3 * 0.6) / (0.3 * 0.6))
    m.set_search(one((BARN, "likely", west), (BARN, "possible", east)))
    reports = m.share("guard", BARN) - background
    weight = {"west": 0.7 / 1.1, "east": 0.4 / 1.1}
    assert m.share("guard", west) == pytest.approx(
        background / 2 + reports * (weight["west"] * 0.8 + weight["east"] * 0.2)
    )
    assert m.share("guard", east) == pytest.approx(
        background / 2 + reports * (weight["east"] * 0.8 + weight["west"] * 0.2)
    )
