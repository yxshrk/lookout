"""What the drone does by itself: looking from high up, going down, closer looks and getting home."""

import math

import numpy as np
import pytest
from conftest import blank_scene

from lookout.belief import Sight, spotting_chance
from lookout.detect import Detection, SimulatedDetector, clothing
from lookout.figures import WEARING, Light
from lookout.onboard import Onboard, Rules
from lookout.scene import Target, generate_scene, place_people_at
from lookout.scout import CLASSES, UNKNOWN
from lookout.sim import Drone, DroneSpec, Frame, GuardrailError, crosses, render_view


class Scripted:
    """Sees one person, with a score that depends on how high the photo was taken from."""

    def __init__(self, x, y, score):
        self.x, self.y, self.score = x, y, score

    def detect(self, frame):
        if not frame.contains(self.x, self.y) or not self.score(frame.altitude):
            return []
        return [Detection(*frame.to_pixel(self.x, self.y), 20, 20, self.score(frame.altitude))]


def fly(score, battery=300, **kwargs):
    events = []
    scene = blank_scene(persons=[Target(60, 45, 1.7, 0.5)], gsd=0.03)
    onboard = Onboard(Drone(scene, DroneSpec(battery_s=battery), **kwargs), Scripted(60, 45, score),
                      emit=lambda kind, **data: events.append((kind, data)))
    while not onboard.drone.landed:
        onboard.step()
    return onboard, events


def looks(events):
    return [round(d["altitude"]) for kind, d in events if kind == "photo" and d["why"] == "check"]


def test_a_clear_person_is_reported_without_going_down():
    onboard, events = fly(lambda altitude: 0.9)
    assert [lead.status for lead in onboard.leads] == ["confirmed"] and looks(events) == []


def test_a_doubtful_one_is_settled_by_one_closer_look():
    onboard, events = fly(lambda altitude: 0.9 if altitude < 28 else 0.55)
    [lead] = onboard.leads
    assert lead.status == "confirmed" and looks(events) == [25]
    assert (lead.x, lead.y) == pytest.approx((60, 45), abs=0.1)
    assert any("Person found" in news for news in onboard.news)


def test_a_rock_is_ruled_out_and_not_reported():
    onboard, events = fly(lambda altitude: 0 if altitude < 28 else 0.55)
    assert [lead.status for lead in onboard.leads] == ["rejected"] and onboard.reports() == []


def test_still_unclear_means_going_lower_and_to_the_side_then_telling_people_so():
    onboard, events = fly(lambda altitude: 0.5)
    assert looks(events) == [25, 17]
    first, second = [d for kind, d in events if kind == "photo" and d["why"] == "check"]
    assert math.dist((first["x"], first["y"]), (second["x"], second["y"])) > 1
    assert [lead.status for lead in onboard.leads] == ["unsure"] and len(onboard.reports()) == 1


class Painted:
    """A high-altitude model that always sees the same thing."""

    def __init__(self, name="buildings"):
        self.kind, self.asked = CLASSES.index(name), 0

    def analyse(self, image, gsd):
        self.asked += 1
        return np.full((60, 80), self.kind, np.uint8)


NOBODY = Scripted(0, 0, lambda altitude: 0)
FAR = {"barn": (500, 300, 540, 340), "gully": (20, 300, 60, 340)}


def far_flight(battery=400, **kwargs):
    events = []
    drone = Drone(blank_scene(600, 400, gsd=0.1), DroneSpec(battery_s=battery), home=(10, 10), no_fly=kwargs.pop("no_fly", ()))
    return Onboard(drone, kwargs.pop("detector", NOBODY), places=FAR, emit=lambda kind, **d: events.append((kind, d)), **kwargs), events


def until(onboard, events, kind, steps=2000):
    for _ in range(steps):
        if any(k == kind for k, _ in events):
            return next(d for k, d in events if k == kind)
        onboard.step()
    raise AssertionError(f"no {kind}")


def test_it_flies_over_high_up_first_and_then_goes_down_to_look_for_people():
    scout = Painted()
    onboard, events = far_flight(scout=scout)
    onboard.add_clue(1, "barn", True, "high")
    while not any(k == "photo" and d["why"] == "own" for k, d in events):
        onboard.step()
    first, then = [d for k, d in events if k == "photo"][:2]
    assert first["why"] == "wide" and first["altitude"] == 100 and then["altitude"] < first["altitude"]
    assert first["cover"]["buildings"] == 1 and scout.asked == 1
    assert "Wide photo over barn: 100% buildings" in onboard.news[0]


def test_ground_past_the_edge_of_the_map_is_not_counted_as_anything():
    scout = Painted("trees")
    onboard, events = far_flight(scout=scout)
    onboard.choose.add_place("corner", (590, 390, 600, 400))
    onboard.survey("corner")
    photo = until(onboard, events, "photo")
    classes = onboard.covers[photo["id"]]
    assert photo["cover"]["trees"] == 1 and 0.1 < (classes == UNKNOWN).mean() < 0.9


def test_the_person_detector_only_works_low_down():
    class Counting:
        heights = []

        def detect(self, frame):
            self.heights.append(frame.altitude)
            return []
    onboard, _ = far_flight(scout=Painted(), detector=Counting())
    onboard.add_clue(1, "barn", True, "high")
    while not onboard.drone.landed:
        onboard.step()
    assert onboard.covers and Counting.heights and max(Counting.heights) < 100


def test_without_a_high_altitude_model_it_stays_low():
    onboard, events = far_flight()
    onboard.add_clue(1, "barn", True, "high")
    while not onboard.drone.landed:
        onboard.step()
    assert {d["why"] for k, d in events if k == "photo"} == {"own"}
    with pytest.raises(GuardrailError, match="no high-altitude model"):
        far_flight()[0].survey("barn")


def test_a_survey_only_looks_from_high_up():
    onboard, events = far_flight(scout=Painted("water"))
    onboard.survey("barn")
    done = until(onboard, events, "task_done")
    assert done["wide"] and all(d["why"] == "wide" for k, d in events if k == "photo")
    assert onboard.map.summary(FAR["barn"])["cover"] == {"water": 1.0}
    with pytest.raises(GuardrailError, match="already"):
        onboard.survey("barn")


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("battery", [60, 150, 400])
def test_it_always_gets_home_with_its_reserve(seed, battery):
    scene = generate_scene(seed, width_m=400, height_m=300, gsd=0.1)
    rng = np.random.default_rng(seed)
    places = {f"place {i}": (x, y, x + 60, y + 50) for i, (x, y) in enumerate(rng.uniform((0, 0), (340, 250), (6, 2)))}
    zone = (150.0, 100.0, 230.0, 190.0)
    drone = Drone(scene, DroneSpec(battery_s=battery), home=(float(rng.uniform(0, 140)), float(rng.uniform(0, 300))), no_fly=(zone,))
    onboard = Onboard(drone, SimulatedDetector(scene, seed), scout=Painted() if seed else None, places=places)
    while not drone.landed:
        if rng.random() < 0.05:  # an agent that keeps changing its mind must not cost it the way home
            place = str(rng.choice(list(places)))
            try:
                [onboard.search, onboard.survey, lambda p: onboard.add_clue(int(rng.integers(5)), p, True, "high"),
                 lambda p: onboard.drop_report(int(rng.integers(5)))][rng.integers(4)](place)
            except GuardrailError:
                pass
        before = drone.x, drone.y
        onboard.step()
        assert not drone.banned(drone.x, drone.y) and (drone.landed or not crosses(before, (drone.x, drone.y), zone))
    assert (drone.x, drone.y) == drone.home and drone.battery >= drone.spec.reserve_s - 1e-6
    assert "safety limit" not in onboard.homeward


def test_orders_come_before_its_own_choice_and_the_latest_one_wins():
    onboard, events = far_flight()
    onboard.search("gully")
    onboard.search("barn")
    assert until(onboard, events, "task_done")["name"] == "barn"
    taken = [d for kind, d in events if kind == "photo"]
    assert taken and all(d["why"] == "order" and d["x"] > 450 for d in taken)
    assert "barn done" in onboard.news[-1]


def test_orders_it_cannot_carry_out_are_refused_and_change_nothing():
    onboard, _ = far_flight(battery=60)
    with pytest.raises(GuardrailError, match="not enough battery"):
        onboard.search("barn")
    with pytest.raises(GuardrailError, match="no place called"):
        onboard.search("castle")
    blocked, _ = far_flight(no_fly=((480, 280, 560, 360),))
    with pytest.raises(GuardrailError, match="no-fly zone"):
        blocked.search("barn")
    searched, _ = far_flight()
    searched.map.add_look(520, 320, 100, 100, 0.999)
    with pytest.raises(GuardrailError, match="already been searched"):
        searched.search("barn")
    assert onboard.task is blocked.task is searched.task is None
    onboard.go_home("test")
    with pytest.raises(GuardrailError, match="going home"):
        onboard.search("barn")


def test_a_new_clue_changes_the_drones_own_plan_but_not_an_order():
    onboard, events = far_flight()
    onboard.step()
    assert onboard.task.by == "own"
    onboard.add_clue(1, "barn", True, "high")
    assert onboard.task is None
    onboard.step()
    assert onboard.task.name.startswith("barn") or onboard.choose.box(onboard.task.name)[2] > 450
    onboard.search("gully")
    onboard.add_clue(2, "barn", True, "high")
    assert onboard.task.name == "gully"


def test_every_choice_comes_with_its_numbers_and_what_it_was_chosen_over():
    onboard, events = far_flight()
    onboard.add_clue(1, "barn", True, "high")
    task = until(onboard, events, "task")
    rate = task["finds"] / task["seconds"]
    assert task["by"] == "own" and 1 <= len(task["others"]) <= 2
    assert all(o["finds"] / o["seconds"] <= rate for o in task["others"])


def test_finding_someone_leaves_fewer_to_look_for():
    onboard, events = far_flight(detector=Scripted(520, 320, lambda altitude: 0.9), missing=3)
    onboard.add_clue(1, "barn", True, "high")
    until(onboard, events, "lead")
    assert onboard.map.found == 1 and onboard.map.weight.sum() == pytest.approx(2)
    assert "in barn" in onboard.news[-1] and "wearing" not in onboard.news[-1]  # there is only bare ground here


@pytest.mark.parametrize("colour", WEARING)
def test_the_colour_of_the_clothes_is_read_from_the_photo(colour):
    """Trousers, hair and shade are in the picture too, so now and then it goes wrong."""
    right = 0
    for seed in range(2):
        for pose in ("lying", "sitting", "standing"):
            scene = place_people_at(blank_scene(24, 18, gsd=0.036), [(12, 9, pose, colour)], decoys=0, seed=seed, light=Light(sun=0))
            frame = Frame(0, scene.image, 12, 9, 33, 0.036, 0)
            right += colour in (clothing(frame, 12, 9) or "").split(" and ")
    assert right >= (3 if colour == "black" else 5)  # black gets lost among the hair, trousers and shade


def test_bare_ground_wears_nothing():
    assert clothing(Frame(0, blank_scene(24, 18, gsd=0.036).image, 12, 9, 33, 0.036, 0), 12, 9) is None


def test_sensible_altitudes_are_kept_to_what_the_drone_can_do():
    onboard, _ = far_flight(rules=Rules(search_altitudes_m=(5.0, 300.0)))
    assert onboard.altitudes == [onboard.drone.min_altitude, 120]


def test_the_search_is_planned_with_what_the_detector_can_really_see():
    poor = Scripted(0, 0, lambda altitude: 0)
    poor.sight = Sight(sees=((0.05, 0.3),))
    by_eyes = {}
    for name, eyes in (("poor", poor), ("simulated", NOBODY)):
        onboard, events = far_flight(detector=eyes)
        until(onboard, events, "photo")
        by_eyes[name] = onboard.map.seen.max(), onboard.photos[max(onboard.photos)].gsd
    assert by_eyes["poor"][0] == pytest.approx(poor.sight.chance(by_eyes["poor"][1]))
    assert by_eyes["simulated"][0] == pytest.approx(spotting_chance(by_eyes["simulated"][1]))
