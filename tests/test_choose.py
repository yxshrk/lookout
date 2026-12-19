"""The maths that picks where to go: finds per second, not the likeliest place."""

import pytest
from conftest import blank_scene

from lookout.belief import Clue, SearchMap, spotting_chance
from lookout.choose import Chooser
from lookout.sim import Drone, DroneSpec


def chooser(width=600.0, height=400.0, battery=600, home=(10.0, 10.0), no_fly=(), wide_m=None, people=1.0):
    scene = blank_scene(width, height, gsd=0.1)
    drone = Drone(scene, DroneSpec(battery_s=battery), home=home, no_fly=no_fly)
    search_map = SearchMap(scene.width_m, scene.height_m, people=people)
    return Chooser(drone, search_map, [46.0, 60.0], wide_m, cruise_over_m=150, spare_s=1)


def say(c, place, trust="high", report=1):
    c.map.add_clue(Clue(report, place, c.box(place), True, trust))


def test_a_likely_place_far_away_can_lose_to_a_fair_one_nearby():
    c = chooser()
    c.add_place("near", (40, 40, 80, 80))
    c.add_place("far", (540, 340, 580, 380))
    say(c, "near", "medium")
    say(c, "far", "high", 2)
    near, far = c.visit("near"), c.visit("far")
    assert far.finds > near.finds and near.per_minute > far.per_minute
    assert _inside(c.ranked()[0], c.box("near"))


def test_with_more_to_gain_the_far_place_wins():
    c = chooser()
    c.add_place("near", (40, 40, 80, 80))
    c.add_place("far", (300, 200, 340, 240))
    say(c, "far")
    assert _inside(c.ranked()[0], c.box("far"))


def test_the_numbers_of_a_visit_add_up():
    c = chooser()
    c.add_place("barn", (200, 10, 240, 40))
    [spot] = c.visit("barn").route
    visit, d = c.visit("barn"), c.drone
    flight = (visit.altitude / d.spec.climb_mps) + d.distance((10, 10), spot) / d.spec.speed_mps
    assert visit.seconds == pytest.approx(flight + d.spec.capture_s)
    size, chance = d.camera.footprint(visit.altitude), spotting_chance(d.camera.gsd(visit.altitude))
    assert visit.finds == pytest.approx(c.map.gain(*spot, *size, chance))
    assert visit.per_minute == pytest.approx(60 * visit.finds / visit.seconds)


def test_ground_already_searched_is_left_alone():
    c = chooser()
    c.add_place("barn", (200, 100, 240, 130))
    say(c, "barn")
    c.map.add_look(220, 115, 120, 120, 0.999)
    assert c.visit("barn") is None and not _inside(c.ranked()[0], c.box("barn"))


def test_nothing_is_offered_that_would_not_leave_enough_to_get_home():
    c = chooser(battery=110)
    c.add_place("far", (540, 340, 580, 380))
    say(c, "far")
    assert c.visit("far") is None
    for visit in c.ranked():
        assert visit.seconds + c.drone.return_cost(*visit.route[-1], visit.altitude) <= 110 - c.drone.spec.reserve_s


def test_clues_out_of_reach_do_not_hide_the_ground_within_reach(monkeypatch):
    monkeypatch.setattr("lookout.choose.LOOK_CLOSELY_AT", 3)
    c = chooser(width=1500.0, battery=110)
    c.add_place("far", (1100, 20, 1400, 380))
    say(c, "far")
    assert len(c.ranked()) == 3 and all(v.route[-1][0] < 600 for v in c.ranked())


def test_the_way_round_a_no_fly_zone_is_counted():
    direct, around = chooser(), chooser(no_fly=((200, 0, 300, 300),))
    for c in (direct, around):
        c.add_place("barn", (400, 20, 440, 60))
    assert around.visit("barn").seconds > direct.visit("barn").seconds + 20
    around.add_place("inside", (230, 100, 270, 140))
    assert around.visit("inside") is None


def test_a_big_place_is_searched_one_part_at_a_time():
    c = chooser()
    c.add_place("town", (0, 0, 600, 400))
    assert c.visit("town").name.startswith("town, ") and len(c.visit("town").route) <= 12
    assert len(c.parts["town"]) == 9 and c.box("town, north-west")[:2] == (0, 0)


def test_ground_right_beside_a_place_has_a_name_too():
    c = chooser()
    c.add_place("barn", (200, 150, 280, 220))
    assert c.box("north of barn") == (200, 80, 280, 150) and c.box("south of barn") == (200, 220, 280, 290)
    assert c.box("east of barn") == (280, 150, 360, 220) and c.box("west of barn") == (120, 150, 200, 220)
    c.add_place("shed", (300, 300, 320, 310))
    assert c.box("north of shed") == (280, 240, 340, 300)  # a small thing has more than its own width beside it
    say(c, "north of barn")
    assert _inside(c.ranked()[0], c.box("north of barn")) and "north of barn" not in c.places
    c.add_place("gate", (0, 0, 30, 3))
    assert c.box("north of gate") is c.box("north of castle") is c.box("north of north of barn") is None
    assert c.visit("north of castle") is None


def test_only_a_long_hop_to_new_ground_starts_with_a_wide_photo():
    c = chooser(wide_m=100.0)
    c.add_place("near", (40, 40, 80, 80))
    c.add_place("far", (400, 200, 440, 240))
    assert c.visit("far").wide_first and not c.visit("near").wide_first
    c.surveyed.append((390, 190, 450, 250))
    assert not c.visit("far").wide_first


def _inside(visit, box):
    x, y = visit.route[0]
    return box[0] - 20 <= x <= box[2] + 20 and box[1] - 20 <= y <= box[3] + 20
