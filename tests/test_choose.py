"""The maths that picks where to go: finds per second, not the likeliest place."""

import pytest
from conftest import blank_scene

from lookout.aircraft import DroneSpec
from lookout.drone.choose import Chooser, Visit
from lookout.drone.pilot import Pilot
from lookout.drone.rules import Rules
from lookout.search.belief import Group, SearchMap
from lookout.search.places import Places
from lookout.simulator.drone import SimulatedDrone
from lookout.vision.sight import spotting_chance


def chooser(width=600.0, height=400.0, battery=600, home=(10.0, 10.0), no_fly=(), wide_m=None, people=1.0):
    scene = blank_scene(width, height, gsd=0.1)
    drone = SimulatedDrone(scene, DroneSpec(battery_s=battery), home=home, no_fly=no_fly)
    search_map = SearchMap(scene.width_m, scene.height_m, people=people)
    rules = Rules(search_altitudes_m=(46.0, 60.0), wide_altitude_m=wide_m or 0, cruise_over_m=150, spare_s=1)
    return Chooser(Pilot(drone, rules, high=wide_m is not None), search_map, Places(scene.width_m, scene.height_m))


def say(c, place, strength="likely", who="guard"):
    """A report puts somebody in a place. Each call is about another person, unless `who` says otherwise."""
    others = [g for g in c.map.groups if g.name not in (who, "others")]
    mine = next((g.targets for g in c.map.groups if g.name == who), ())
    c.map.set_search([*others, Group(who, 1, (*mine, (c.box(place), strength)))])


def best_visit(c: Chooser, name: str) -> Visit | None:
    """The best visit to a place, or to a part of it, among everything that is worth doing."""
    return next((v for v in c.ranked() if v.name == name or v.name.startswith(f"{name}, ")), None)


def test_a_likely_place_far_away_can_lose_to_a_fair_one_nearby():
    c = chooser()
    c.places.add("near", (40, 40, 80, 80))
    c.places.add("far", (540, 340, 580, 380))
    say(c, "near", "possible", who="walker")
    say(c, "far", "likely")
    near, far = best_visit(c, "near"), best_visit(c, "far")
    assert far.finds > near.finds and near.finds / near.seconds > far.finds / far.seconds
    assert _inside(c.ranked()[0], c.box("near"))


def test_with_more_to_gain_the_far_place_wins():
    c = chooser()
    c.places.add("near", (40, 40, 80, 80))
    c.places.add("far", (300, 200, 340, 240))
    say(c, "far")
    assert _inside(c.ranked()[0], c.box("far"))


def test_the_numbers_of_a_visit_add_up():
    c = chooser()
    c.places.add("barn", (200, 10, 240, 40))
    say(c, "barn")
    [spot] = best_visit(c, "barn").route
    visit, d = best_visit(c, "barn"), c.drone
    flight = (visit.altitude / d.spec.climb_mps) + d.distance((10, 10), spot) / d.spec.speed_mps
    assert visit.seconds == pytest.approx(flight + d.spec.capture_s)
    size, chance = d.camera.footprint(visit.altitude), spotting_chance(d.camera.gsd(visit.altitude))
    assert visit.finds == pytest.approx(c.map.gains([spot], *size, chance)[0])


def test_ground_already_searched_is_left_alone():
    c = chooser()
    c.places.add("barn", (200, 100, 240, 130))
    say(c, "barn")
    for _ in range(4):  # nothing has been measured beyond a fourth look, so nothing more is expected of one
        c.map.add_look(220, 115, 120, 120, 0.999)
    assert best_visit(c, "barn") is None and not any(_inside(v, c.box("barn")) for v in c.ranked())


def test_nothing_is_offered_that_would_not_leave_enough_to_get_home():
    c = chooser(battery=110)
    c.places.add("far", (540, 340, 580, 380))
    say(c, "far")
    assert best_visit(c, "far") is None
    for visit in c.ranked():
        assert visit.seconds + c.drone.return_cost(*visit.route[-1], visit.altitude) <= 110 - c.drone.spec.reserve_s


def test_clues_out_of_reach_do_not_hide_the_ground_within_reach(monkeypatch):
    monkeypatch.setattr("lookout.drone.choose.LOOK_CLOSELY_AT", 3)
    c = chooser(width=1500.0, battery=110)
    c.places.add("far", (1100, 20, 1400, 380))
    say(c, "far")
    assert len(c.ranked()) == 3 and all(v.route[-1][0] < 600 for v in c.ranked())


def test_the_way_round_a_no_fly_zone_is_counted():
    direct, around = chooser(), chooser(no_fly=((200, 0, 300, 300),))
    for c in (direct, around):
        c.places.add("barn", (400, 20, 440, 60))
        say(c, "barn")
    assert best_visit(around, "barn").seconds > best_visit(direct, "barn").seconds + 20
    around.places.add("inside", (230, 100, 270, 140))
    say(around, "inside")
    assert best_visit(around, "inside") is None


def test_a_big_place_is_searched_one_part_at_a_time():
    c = chooser()
    c.places.add("town", (0, 0, 600, 400))
    assert best_visit(c, "town").name.startswith("town, ") and len(best_visit(c, "town").route) <= 12
    assert len(c.places.parts["town"]) == 9 and c.box("town, north-west")[:2] == (0, 0)


def test_ground_right_beside_a_place_has_a_name_too():
    c = chooser()
    c.places.add("barn", (200, 150, 280, 220))
    assert c.places.find("north of barn") == (200, 80, 280, 150) and c.places.find("south of barn") == (
        200,
        220,
        280,
        290,
    )
    assert c.places.find("east of barn") == (280, 150, 360, 220) and c.places.find("west of barn") == (
        120,
        150,
        200,
        220,
    )
    c.places.add("shed", (300, 300, 320, 310))
    assert c.places.find("north of shed") == (280, 240, 340, 300)  # a small thing has more than its own width beside it
    say(c, "north of barn")
    assert _inside(c.ranked()[0], c.places.find("north of barn")) and "north of barn" not in c.places.named
    c.places.add("gate", (0, 0, 30, 3))
    assert (
        c.places.find("north of gate")
        is c.places.find("north of castle")
        is c.places.find("north of north of barn")
        is None
    )


def test_only_a_long_hop_to_new_ground_starts_with_a_wide_photo():
    c = chooser(wide_m=100.0)
    c.places.add("near", (40, 40, 80, 80))
    c.places.add("far", (400, 200, 440, 240))
    say(c, "near", who="walker")
    say(c, "far")
    assert best_visit(c, "far").wide_first and not best_visit(c, "near").wide_first
    c.surveyed_from_high((390, 190, 450, 250))
    assert not best_visit(c, "far").wide_first


def _inside(visit, box):
    x, y = visit.route[0]
    return box[0] - 20 <= x <= box[2] + 20 and box[1] - 20 <= y <= box[3] + 20


def test_a_large_find_far_away_gets_its_last_chance_before_small_ones_nearby():
    c = chooser(width=1500.0, battery=340)
    c.places.add("near", (40, 40, 80, 80))
    c.places.add("far", (1300, 300, 1340, 340))
    say(c, "near", "possible", who="walker")
    say(c, "far", "likely")
    first, far = c.ranked()[0], best_visit(c, "far")
    assert _inside(first, c.box("near")) and far.finds > first.finds  # by finds per second alone, near wins
    chosen, rest = c.best()
    assert _inside(chosen, c.box("far")) and first in rest  # but after it, the battery would no longer reach far
    c.drone.spec = DroneSpec(battery_s=600)
    c.drone.battery = 600
    assert _inside(c.best()[0], c.box("near"))  # with battery for both, the order by finds per second stands


def test_a_second_visit_takes_its_photos_from_a_little_to_the_side():
    c = chooser()
    c.places.add("barn", (200, 100, 240, 130))
    say(c, "barn")
    first = best_visit(c, "barn")
    for x, y in first.route:
        c.map.add_look(x, y, *c.drone.camera.footprint(first.altitude), 0.3)
    again = best_visit(c, "barn")
    assert again and again.finds < first.finds / 2 and again.route[0] != first.route[0]
