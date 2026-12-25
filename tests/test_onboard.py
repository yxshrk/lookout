"""What the drone does by itself: looking from high up, going down, closer looks and getting home."""

import math
from concurrent.futures import wait

import numpy as np
import pytest
from conftest import blank_scene, checked
from empty_answer import nothing
from stand_in_judge import StandInJudge

from lookout.aircraft import DroneSpec, Frame
from lookout.drone.news import EndedVisit, SeenPerson
from lookout.drone.onboard import Onboard
from lookout.drone.rules import Rules
from lookout.geometry import crosses
from lookout.search.answer import Cleared, GroundReading, PersonChange, Target
from lookout.simulator.body import WEARING
from lookout.simulator.country import generate_scene
from lookout.simulator.detector import SimulatedDetector
from lookout.simulator.drone import SimulatedDrone
from lookout.simulator.figures import Light
from lookout.simulator.people import place_people_at
from lookout.simulator.scene import Placed
from lookout.vision.detect import Detection, Detector, clothing
from lookout.vision.scout import CLASSES, UNKNOWN
from lookout.vision.sight import Sight, spotting_chance


class Scripted(Detector):
    """Sees one person, with a score that depends on how high the photo was taken from."""

    def __init__(self, x, y, score):
        self.x, self.y, self.score = x, y, score

    def detect(self, frame, lowest=None):
        if not frame.contains(self.x, self.y) or not self.score(frame.altitude):
            return []
        return [Detection(*frame.to_pixel(self.x, self.y), 20, 20, self.score(frame.altitude))]


def fly(score, battery=300, **kwargs):
    events = []
    scene = blank_scene(persons=[Placed(60, 45, 1.7, 0.5)], gsd=0.03)
    onboard = Onboard(
        SimulatedDrone(scene, DroneSpec(battery_s=battery), **kwargs),
        Scripted(60, 45, score),
        emit=lambda e: events.append(checked(e)),
    )
    while not onboard.drone.landed:
        onboard.step()
    return onboard, events


def say(onboard, place, who="guard", strength="likely", report=1, wears=(), how_many=1):
    """What the agent does with a report: somebody is in a place."""
    onboard.search.case.sources.add_report(0, "brief", "People are missing.")
    onboard.search.case.sources.add_report(report, "Caller", "They are there.")
    known = any(p.name == who for p in onboard.search.case.people)
    people = [] if known else [PersonChange(person=who, how_many=how_many, wears=list(wears), status=None, source="0")]
    refused = onboard.update(
        nothing().model_copy(
            update={
                "people": people,
                "targets": [Target(person=who, place=place, strength=strength, source=str(report))],
            }
        )
    )
    assert refused == []


def looks(events):
    return [round(d["altitude"]) for kind, d in events if kind == "photo" and d["why"] == "check"]


def test_a_clear_person_is_reported_without_going_down():
    onboard, events = fly(lambda altitude: 0.9)
    assert [lead.status for lead in onboard.leads.all] == ["confirmed"] and looks(events) == []


def test_a_doubtful_one_is_settled_by_one_closer_look():
    onboard, events = fly(lambda altitude: 0.9 if altitude < 28 else 0.55)
    [lead] = onboard.leads.all
    assert lead.status == "confirmed" and looks(events) == [25]
    assert (lead.x, lead.y) == pytest.approx((60, 45), abs=0.1)
    [seen] = [item for item in onboard.unread.items if isinstance(item, SeenPerson)]
    assert seen.name == "S1" and seen.words.startswith("one person") and len(onboard.reported()) == 1


def test_a_rock_is_ruled_out_and_not_reported():
    onboard, events = fly(lambda altitude: 0 if altitude < 28 else 0.55)
    assert (
        [lead.status for lead in onboard.leads.all] == ["rejected"]
        and onboard.reported() == []
        and onboard.search.sightings == []
    )


def test_still_unclear_means_going_lower_and_to_the_side_then_telling_people_so():
    onboard, events = fly(lambda altitude: 0.5)
    assert looks(events) == [25, 17]
    first, second = [d for kind, d in events if kind == "photo" and d["why"] == "check"]
    assert math.dist((first["x"], first["y"]), (second["x"], second["y"])) > 1
    assert [lead.status for lead in onboard.leads.all] == ["unsure"] and len(onboard.reported()) == 1
    assert onboard.unread.items[0].words.startswith("possibly a person")


class Painted:
    """A high-altitude model that always sees the same thing."""

    def __init__(self, name="buildings"):
        self.kind, self.asked = CLASSES.index(name), 0

    def analyse(self, image, gsd):
        self.asked += 1
        return np.full((60, 80), self.kind, np.uint8)


NOBODY = Scripted(0, 0, lambda altitude: 0)
FAR = {"barn": (500, 300, 540, 340), "gully": (20, 300, 60, 340)}


def with_places(onboard: Onboard, places: dict[str, tuple]) -> Onboard:
    for name, box in places.items():
        onboard.search.places.add(name, box)
    return onboard


def far_flight(battery=400, **kwargs):
    events = []
    drone = SimulatedDrone(
        blank_scene(600, 400, gsd=0.1), DroneSpec(battery_s=battery), home=(10, 10), no_fly=kwargs.pop("no_fly", ())
    )
    onboard = Onboard(drone, kwargs.pop("detector", NOBODY), emit=lambda e: events.append(checked(e)), **kwargs)
    return with_places(onboard, FAR), events


def until(onboard, events, kind, steps=2000):
    for _ in range(steps):
        if any(k == kind for k, _ in events):
            return next(d for k, d in events if k == kind)
        onboard.step()
    raise AssertionError(f"no {kind}")


def test_it_flies_over_high_up_first_and_then_goes_down_to_look_for_people():
    scout = Painted()
    onboard, events = far_flight(scout=scout)
    say(onboard, "barn")
    while not any(k == "photo" and d["why"] == "own" for k, d in events):
        onboard.step()
    first, then = [d for k, d in events if k == "photo"][:2]
    assert first["why"] == "wide" and first["altitude"] == 100 and then["altitude"] < first["altitude"]
    assert first["cover"]["buildings"] == 1 and scout.asked == 1
    ((box, when),) = onboard.wide_at
    # a wide photo is not news by itself
    assert box[0] < 520 < box[2] and 0 < when < onboard.drone.t and onboard.unread.items == []


def test_ground_past_the_edge_of_the_map_is_not_counted_as_anything():
    onboard, events = far_flight(scout=Painted("trees"))
    onboard.drone.set_altitude(100)
    onboard.drone.fly_to(590, 390)
    onboard.look(onboard.drone.capture(), "wide")
    photo = next(d for k, d in events if k == "photo")
    classes = onboard.covers[photo["id"]]
    assert photo["cover"]["trees"] == 1 and 0.1 < (classes == UNKNOWN).mean() < 0.9


def test_the_person_detector_only_works_low_down():
    class Counting(Detector):
        heights = []

        def detect(self, frame, lowest=None):
            self.heights.append(frame.altitude)
            return []

    onboard, _ = far_flight(scout=Painted(), detector=Counting())
    say(onboard, "barn")
    while not onboard.drone.landed:
        onboard.step()
    assert onboard.covers and Counting.heights and max(Counting.heights) < 100


def test_without_a_high_altitude_model_it_stays_low():
    onboard, events = far_flight()
    say(onboard, "barn")
    while not onboard.drone.landed:
        onboard.step()
    assert {d["why"] for k, d in events if k == "photo"} == {"own"}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("battery", [60, 150, 400])
def test_it_always_gets_home_with_its_reserve(seed, battery):
    scene = generate_scene(seed, width_m=400, height_m=300, gsd=0.1)
    rng = np.random.default_rng(seed)
    places = {f"place {i}": (x, y, x + 60, y + 50) for i, (x, y) in enumerate(rng.uniform((0, 0), (340, 250), (6, 2)))}
    zone = (150.0, 100.0, 230.0, 190.0)
    drone = SimulatedDrone(
        scene,
        DroneSpec(battery_s=battery),
        home=(float(rng.uniform(0, 140)), float(rng.uniform(0, 300))),
        no_fly=(zone,),
    )
    onboard = Onboard(drone, SimulatedDetector(scene, seed), scout=Painted() if seed else None, missing=4)
    with_places(onboard, places)
    for number in range(5):
        onboard.search.case.sources.add_report(number, "Caller", "Somebody is somewhere.")
    while not drone.landed:
        if rng.random() < 0.05:  # an agent that keeps changing its mind must not cost it the way home
            place, source, who = (
                str(rng.choice(list(places))),
                str(rng.integers(5)),
                str(rng.choice(["guard", "couple", "others"])),
            )
            onboard.update(
                nothing().model_copy(
                    update=[
                        {"people": [PersonChange(person="guard", how_many=1, wears=[], status=None, source=source)]},
                        {"targets": [Target(person=who, place=place, strength="likely", source=source)]},
                        {"cleared": [Cleared(place=place, source=source)]},
                        {
                            "people": [
                                PersonChange(person="guard", how_many=None, wears=[], status="safe", source=source)
                            ]
                        },
                        {"retract": [source]},
                    ][rng.integers(5)]
                )
            )
        before = drone.x, drone.y
        onboard.step()
        assert not drone.banned(drone.x, drone.y) and (drone.landed or not crosses(before, (drone.x, drone.y), zone))
    assert (drone.x, drone.y) == drone.home and drone.battery >= drone.spec.reserve_s - 1e-6
    assert "safety limit" not in onboard.homeward


def test_the_agent_cannot_fly_the_drone_but_a_target_turns_it_round():
    onboard, events = far_flight()
    assert not any(callable(getattr(onboard, order, None)) for order in ("search", "survey", "add_clue", "fly_to"))
    onboard.step()
    assert onboard.task is not None
    say(onboard, "barn")
    assert onboard.task is None  # the map has changed, so the drone chooses again
    onboard.step()
    assert onboard.task.name.startswith("barn") or onboard.search.places.box(onboard.task.name)[2] > 450
    task = onboard.task
    assert onboard.update(nothing("nothing new")) == [] and onboard.task is task  # nothing changed, so it carries on


def test_what_the_agent_gets_wrong_is_refused_and_changes_nothing():
    onboard, _ = far_flight()
    say(onboard, "barn")
    before = onboard.search.map.weight.copy()
    refused = onboard.update(
        nothing().model_copy(
            update={
                "targets": [
                    Target(person="guard", place="castle", strength="likely", source="1"),
                    Target(person="guard", place="gully", strength="likely", source="9"),
                ],
                "people": [PersonChange(person="guard", how_many=None, wears=[], status="safe", source="S1")],
            }
        )
    )
    assert len(refused) == 3 and np.allclose(onboard.search.map.weight, before)
    assert (
        onboard.update(
            nothing().model_copy(
                update={
                    "targets": [Target(person="guard", place="North of the gully", strength="possible", source="1")]
                }
            )
        )
        == []
    )
    assert onboard.search.map.share("guard", onboard.search.places.box("north of gully")) > 0.1


def test_safe_people_and_cleared_places_leave_the_search():
    onboard, _ = far_flight(missing=3)
    say(onboard, "barn", who="brothers", how_many=2)
    assert (
        onboard.search.map.weight.sum() == pytest.approx(3)
        and onboard.search.map.summary(FAR["barn"])["expected"] > 1.4
    )
    onboard.search.case.sources.add_report(2, "Boat crew", "We have the brothers.")
    # the team knows its boat crew picked them up
    onboard.search.case.roster.confirms = lambda report, person, how_many: report == 2
    onboard.update(
        nothing().model_copy(
            update={"people": [PersonChange(person="brothers", how_many=None, wears=[], status="safe", source="2")]}
        )
    )
    assert onboard.search.map.weight.sum() == pytest.approx(1) and [g.name for g in onboard.search.map.groups] == [
        "others"
    ]
    onboard.update(nothing().model_copy(update={"retract": ["2"]}))  # they were somebody else's children
    assert (
        onboard.search.map.weight.sum() == pytest.approx(3)
        and onboard.search.map.summary(FAR["barn"])["expected"] > 1.4
    )
    before = onboard.search.map.summary(FAR["gully"])["expected"]
    onboard.update(nothing().model_copy(update={"cleared": [Cleared(place="gully", source="1")]}))
    assert onboard.search.map.summary(FAR["gully"])["expected"] == pytest.approx(before / 10, rel=0.05)


def test_every_choice_comes_with_its_numbers_and_what_it_was_chosen_over():
    onboard, events = far_flight()
    say(onboard, "barn")
    task = until(onboard, events, "task")
    rate = task["finds"] / task["seconds"]
    assert 1 <= len(task["others"]) <= 2
    assert all(o["finds"] / o["seconds"] <= rate for o in task["others"])


def test_somebody_seen_is_a_sighting_and_not_a_find():
    onboard, events = far_flight(detector=Scripted(520, 320, lambda altitude: 0.9), missing=3)
    say(onboard, "barn")
    until(onboard, events, "sighting")
    [seen] = onboard.search.sightings
    chance = seen.likely["guard"]
    assert seen.place == "barn" and 0.05 < chance < 0.95 and seen.likely.get("others", 0) < chance
    assert seen.others == pytest.approx(
        1 / (5 + sum(500 <= x <= 540 and 300 <= y <= 340 for x, y in onboard.search.photos_at))
    )
    # nobody is crossed off
    assert onboard.search.map.weight.sum() == pytest.approx(3 - chance - 2 * seen.likely.get("others", 0))
    # the team hears of it
    assert [p.status for p in onboard.search.case.people] == ["missing"] and len(onboard.reported()) == 1
    news = next(item for item in onboard.unread.items if isinstance(item, SeenPerson))
    # bare ground here
    assert "in barn" in news.words and "clothes" not in news.words and news.likely["guard"] == chance
    assert onboard.unread.wake == (chance >= 0.25)


def test_a_sighting_is_recorded_under_the_place_it_was_weighed_in():
    """Two places can overlap. The smaller one counts, also where the target is the bigger one."""
    events = []
    drone = SimulatedDrone(blank_scene(persons=[Placed(60, 45, 1.7, 0.5)], gsd=0.03), DroneSpec(battery_s=300))
    onboard = Onboard(
        drone,
        Scripted(60, 45, lambda altitude: 0.9),
        emit=lambda e: events.append(checked(e)),
    )
    with_places(onboard, {"park": (30, 20, 90, 70), "yard": (50, 35, 70, 55)})
    say(onboard, "park")
    while not drone.landed:
        onboard.step()
    [told] = [d for kind, d in events if kind == "sighting"]
    assert told["place"] == onboard.search.sightings[0].place == "yard"


def test_clothes_that_fit_make_a_sighting_more_likely_also_when_reported_afterwards():
    onboard, events = far_flight(detector=Scripted(520, 320, lambda altitude: 0.9), missing=2)
    say(onboard, "barn")
    until(onboard, events, "sighting")
    [seen] = onboard.search.sightings
    seen.wearing = "orange and black"
    plain = seen.likely["guard"]
    for colours, expected in ((["orange"], "more"), (["blue"], "less"), (["black"], "same")):
        onboard.search.case.sources.add_report(2, "Wife", "What he wears.")
        onboard.update(
            nothing().model_copy(
                update={"people": [PersonChange(person="guard", how_many=None, wears=colours, status=None, source="2")]}
            )
        )
        now = seen.likely["guard"]
        assert {"more": now > plain, "less": now < plain / 1.5, "same": now == pytest.approx(plain)}[expected]
        onboard.update(nothing().model_copy(update={"retract": ["2"]}))
        assert seen.likely["guard"] == pytest.approx(plain)
        onboard.search.case.sources.taken_back.discard("2")
    onboard.update(nothing().model_copy(update={"retract": ["S1"]}))  # the agent can set a sighting aside
    assert onboard.search.map.weight.sum() == pytest.approx(2)


def test_the_agent_hears_how_a_visit_to_a_target_ended_also_when_nobody_was_seen():
    onboard, events = far_flight()
    say(onboard, "barn")
    visit = until(onboard, events, "visit")
    [news] = onboard.unread.items
    assert (
        news == EndedVisit("V1", "barn", visit["photos"], ())
        and onboard.search.case.sources.visits == {"V1": "barn"}
        and visit["photos"] >= 1
        and onboard.unread.wake
    )
    assert sum(500 <= x <= 540 and 300 <= y <= 340 for x, y in onboard.search.photos_at) == visit["photos"]
    assert 0 < visit["searched"] < 1


def test_after_an_empty_visit_the_drone_can_be_sent_to_the_rest_of_the_place():
    onboard, events = far_flight()
    # the reading: the barn is dry only in its western half
    classes = np.full((400, 600), CLASSES.index("water"), np.uint8)
    classes[300:340, 500:520] = CLASSES.index("buildings")
    w, h = onboard.drone.scene.width_m, onboard.drone.scene.height_m
    onboard.search.map.add_cover(w / 2, h / 2, w, h, classes)
    say(onboard, "barn")
    (x0, y0, x1, y1), middle = FAR["barn"], 520
    wet, dry = (middle, y0, x1, y1), (x0, y0, middle, y1)
    onboard.search.case.sources.add_visit("barn")
    before = {box: onboard.search.map.share("guard", box) for box in (wet, dry, FAR["barn"])}
    assert before[dry] > 5 * before[wet]
    line = GroundReading(person="guard", place="barn", reading="any", source="V1")
    assert onboard.update(nothing().model_copy(update={"ground": [line]})) == [] and onboard.task is None
    assert onboard.search.map.share("guard", wet) == pytest.approx(onboard.search.map.share("guard", dry), rel=0.05)
    assert onboard.search.map.share("guard", FAR["barn"]) == pytest.approx(before[FAR["barn"]])


def test_photos_of_ground_no_report_points_to_are_not_news():
    onboard, events = far_flight()
    while not onboard.drone.landed:
        onboard.step()
    assert onboard.search.photos_at and onboard.unread.items == [] and not onboard.unread.wake


@pytest.mark.parametrize("colour", WEARING)
def test_the_colour_of_the_clothes_is_read_from_the_photo(colour):
    """Trousers, hair and shade are in the picture too, so now and then it goes wrong."""
    right = 0
    for seed in range(2):
        for pose in ("lying", "sitting", "standing"):
            scene = place_people_at(
                blank_scene(24, 18, gsd=0.036), [(12, 9, pose, colour)], decoys=0, seed=seed, light=Light(sun=0)
            )
            frame = Frame(0, scene.image, 12, 9, 33, 0.036, 0)
            right += colour in (clothing(frame, 12, 9) or "").split(" and ")
    assert right >= (3 if colour == "black" else 5)  # black gets lost among the hair, trousers and shade


def test_bare_ground_wears_nothing():
    assert clothing(Frame(0, blank_scene(24, 18, gsd=0.036).image, 12, 9, 33, 0.036, 0), 12, 9) is None


def test_sensible_altitudes_are_kept_to_what_the_drone_can_do():
    onboard, _ = far_flight(rules=Rules(search_altitudes_m=(5.0, 300.0)))
    assert onboard.pilot.altitudes == [onboard.drone.min_altitude, 120]


def test_the_search_is_planned_with_what_the_detector_can_really_see():
    poor = Scripted(0, 0, lambda altitude: 0)
    poor.sight = Sight(sees=((0.05, 0.3),))
    by_eyes = {}
    for name, eyes in (("poor", poor), ("simulated", NOBODY)):
        onboard, events = far_flight(detector=eyes)
        until(onboard, events, "photo")
        by_eyes[name] = onboard.search.map.seen.max(), onboard.photos[max(onboard.photos)].gsd
    assert by_eyes["poor"][0] == pytest.approx(poor.sight.chance(by_eyes["poor"][1]))
    assert by_eyes["simulated"][0] == pytest.approx(spotting_chance(by_eyes["simulated"][1]))


def test_a_part_named_by_the_agent_draws_the_drone_there_first():
    onboard, _ = far_flight()
    road = (100, 300, 580, 340)
    onboard.search.places.add("road", road)
    assert (
        onboard.search.places.parts_of("road") == ("west", "middle", "east")
        and onboard.search.places.parts_of("barn") == ()
    )
    say(onboard, "road")
    onboard.step()
    whole = onboard.task.name
    onboard.search.case.sources.add_report(2, "Caller", "At the far west end of the road.")
    line = Target(person="guard", place="road", strength="likely", source="1", part="west", because="2")
    assert onboard.update(nothing().model_copy(update={"targets": [line]})) == [] and onboard.task is None
    onboard.step()
    assert onboard.task.name == "road, west" != whole
    west, east = (onboard.search.places.part_box("road", part) for part in ("west", "east"))
    # 80% and 10%, beside a little background
    assert onboard.search.map.share("guard", west) > 5 * onboard.search.map.share("guard", east)


def test_a_side_is_the_whole_strip_along_that_edge_and_a_corner_is_one_cell():
    onboard, _ = far_flight()
    onboard.search.places.add("streets", (100, 100, 400, 280))  # cut 3 by 3, into cells of 100 x 60 m
    assert onboard.search.places.parts_of("streets") == (
        "north",
        "south",
        "east",
        "west",
        "north-west",
        "north-east",
        "middle",
        "south-west",
        "south-east",
    )
    assert onboard.search.places.part_box("streets", "north") == (100, 100, 400, 160)
    assert onboard.search.places.part_box("streets", "west") == (100, 100, 200, 280)
    assert onboard.search.places.part_box("streets", "north-west") == (100, 100, 200, 160)
    assert onboard.search.places.part_box("streets", "middle") == (200, 160, 300, 220)
    onboard.search.places.add("road", (100, 300, 580, 340))
    assert (
        onboard.search.places.parts_of("road") == ("west", "middle", "east")
        and onboard.search.places.part_box("road", "north") is None
    )


# ----------------------------------------------------------- the second look (part D)


class Cut(Scripted):
    """A detector with a cut-off, as a trained one has. It remembers how low it was last asked to go."""

    def __init__(self, x, y, score, threshold=0.62):
        super().__init__(x, y, score)
        self.threshold = threshold

    def detect(self, frame, lowest=None):
        self.asked = self.threshold if lowest is None else lowest
        return [d for d in super().detect(frame) if d.score >= self.asked]


def judged(judge, score=0.35, battery=300):
    events = []
    scene = blank_scene(persons=[Placed(60, 45, 1.7, 0.5)], gsd=0.03)
    detector = Cut(60, 45, lambda altitude: score)
    onboard = Onboard(
        SimulatedDrone(scene, DroneSpec(battery_s=battery)),
        detector,
        emit=lambda e: events.append(checked(e)),
        judge=judge,
    )
    while not onboard.drone.landed or onboard.judging:
        onboard.step()
        # every verdict is in before the next photo, however busy the computer
        wait([call.answers for call in onboard.second_looks.out])
    return onboard, events, detector


def test_without_a_judge_an_unsure_spot_is_dropped():
    onboard, _, detector = judged(None)
    assert onboard.leads.all == [] and detector.asked == 0.62


def test_a_spot_the_judge_calls_a_person_is_an_unsure_sighting_and_is_not_judged_again():
    judge = StandInJudge("person")
    onboard, events, detector = judged(judge)
    [lead] = onboard.leads.all
    assert (
        detector.asked == 0.20
        and detector.threshold == 0.62
        and lead.status == "unsure"
        and "Second look" in lead.note
        and len(onboard.reported()) == 1
    )
    assert judge.sheets == [1] and [k for k, _ in events].count("judged") == 1
    assert looks(events) == []  # a judged spot gets no closer look


@pytest.mark.parametrize("judge", [StandInJudge("not a person"), StandInJudge("cannot tell"), StandInJudge(fail=True)])
def test_anything_but_person_or_a_failed_call_adds_nothing_and_the_drone_gets_home(judge):
    onboard, events, _ = judged(judge)
    assert onboard.leads.all == [] and onboard.reported() == [] and onboard.drone.landed and judge.sheets
    assert onboard.drone.x == onboard.drone.home[0] and onboard.drone.y == onboard.drone.home[1]


def test_clear_spots_take_the_old_path_and_spots_beside_them_are_not_judged():
    judge = StandInJudge("person")
    onboard, _, _ = judged(judge, score=0.9)
    assert [lead.status for lead in onboard.leads.all] == ["confirmed"] and judge.sheets == []


@pytest.mark.parametrize("fail", [False, True])
def test_with_a_judge_a_photo_counts_for_more_once_its_verdict_is_in_and_not_if_the_call_fails(fail):
    sure = Sight(((0.001, 0.95), (1.0, 0.95)))  # with this judge, 95% of people are spotted in any photo
    onboard, _, _ = judged(StandInJudge("not a person", fail=fail, sight=sure))
    # ground round the person: every photo of it had a call
    here = onboard.search.map.best[onboard.search.map.cells(55, 40, 65, 50)]
    alone = max(Sight().chance(f.gsd) for f in onboard.photos.values() if f.contains(60, 45))
    assert here.max() == pytest.approx(alone if fail else 0.95)
    # photos with nothing unsure count at the judge's rate at once
    assert onboard.search.map.best.max() == pytest.approx(0.95)


def test_a_visit_is_told_to_the_agent_only_once_the_judge_has_answered_and_with_what_it_found():
    judge = StandInJudge("person", seconds=0.05)
    onboard, events = far_flight(detector=Cut(520, 320, lambda altitude: 0.35), missing=3, judge=judge)
    say(onboard, "barn")
    visit = until(onboard, events, "visit", steps=20000)
    assert visit["sightings"] == ["S1"] and onboard.leads.all[0].status == "unsure"
    assert onboard.search.sightings[0].others == pytest.approx(1 / (judge.others_in + visit["photos"]))


# ----------------------------------------------------------- two people side by side, and spots that were ruled out


class Several(Scripted):
    """Boxes at these spots, (x, y, score by photo), however high the photo was taken from."""

    def __init__(self, *spots, threshold=0.0):
        self.spots, self.threshold = spots, threshold

    def detect(self, frame, lowest=None):
        found = [
            (x, y, score(frame) if callable(score) else score) for x, y, score in self.spots if frame.contains(x, y)
        ]
        return [
            Detection(*frame.to_pixel(x, y), 20, 20, score)
            for x, y, score in found
            if score and score >= (self.threshold if lowest is None else lowest)
        ]


def over(detector, *altitudes, judge=None, rules=Rules()):
    """Photos of the same ground, one after another, from these heights. Every verdict is in before the next."""
    scene = blank_scene(persons=[Placed(60, 45, 1.7, 0.5)], gsd=0.03)
    drone, events = SimulatedDrone(scene, DroneSpec(battery_s=600)), []
    onboard = Onboard(drone, detector, rules, emit=lambda e: events.append(checked(e)), judge=judge)
    for altitude in altitudes:
        drone.set_altitude(altitude)
        drone.fly_to(60, 45)
        frame = drone.capture()
        onboard.look(frame, "check")
        wait([call.answers for call in onboard.second_looks.out])
        onboard.collect()
    return onboard


@pytest.mark.parametrize("apart, people", [(1.0, 1), (1.6, 2), (2.5, 2)])
def test_two_boxes_in_one_photo_are_two_people_unless_they_are_as_close_as_one_boxed_twice(apart, people):
    onboard = over(Several((60, 45, 0.9), (60 + apart, 45, 0.85)), 40, 30, 40)
    assert [round(r.x - 60, 1) for r in onboard.reported()] == [0, apart][:people]  # and later photos add nobody


def test_people_in_the_same_photo_do_not_count_against_each_other_but_earlier_ones_do():
    onboard = over(Several((60, 45, 0.9), (63, 45, 0.85), (66, 45, lambda f: 0.8 * (f.index > 0))), 40, 40)
    first, beside, later = (s.others for s in onboard.search.sightings)
    assert beside == pytest.approx(first)  # one photo, one chance
    assert later > first  # the two from the photo before still count


def test_one_person_whose_box_moves_a_little_is_still_one():
    onboard = over(
        Several((60, 45, lambda f: 0.9 * (f.altitude > 35)), (61.8, 45, lambda f: 0.9 * (f.altitude < 35))), 40, 30, 40
    )
    assert len(onboard.reported()) == 1


def test_a_closer_look_at_two_people_settles_each_on_its_own_score():
    one, two = (60, 45, lambda f: 0.6 if f.altitude > 26 else 0.9), (62, 45, lambda f: 0.6 if f.altitude > 26 else 0.0)
    onboard = over(Several(one, two), 40, 25)
    assert [(round(v.x), v.status) for v in onboard.leads.all] == [(60, "confirmed"), (62, "rejected")]


def test_a_spot_that_was_ruled_out_is_reported_once_it_is_seen_clearly():
    scores = iter([0.55, 0.0, 0.6, 0.95, 0.95])
    onboard = over(Several((60, 45, lambda f: next(scores))), 40, 25, 40)
    # as doubtful as before: no second closer look
    assert [v.status for v in onboard.leads.all] == ["rejected"] and onboard.reported() == []
    scores = iter([0.55, 0.0, 0.6, 0.95, 0.95])
    onboard = over(Several((60, 45, lambda f: next(scores))), 40, 25, 40, 40, 40)
    assert [v.status for v in onboard.leads.all] == ["confirmed"] and len(onboard.reported()) == len(
        onboard.search.sightings
    ) == 1


def test_a_spot_that_was_ruled_out_does_not_hide_somebody_beside_it():
    onboard = over(
        Several(
            (60, 45, lambda f: 0.55 * (f.index == 0)), (62, 45, lambda f: 0.55 * (f.index == 2) or 0.9 * (f.index == 3))
        ),
        40,
        25,
        40,
        25,
    )
    assert [(round(v.x), v.status) for v in onboard.leads.all] == [(60, "rejected"), (62, "confirmed")]


def test_a_person_seen_a_little_nearer_to_a_ruled_out_spot_is_still_the_same_person():
    known, moved = (60, 45, lambda f: 0.9 * (f.index < 2)), (61.2, 45, lambda f: 0.9 * (f.index == 2))
    decoy = (62, 45, lambda f: 0.55 * (f.index == 0))
    onboard = over(Several(known, moved, decoy), 40, 25, 40)
    assert [(round(v.x), v.status) for v in onboard.leads.all] == [(60, "confirmed"), (62, "rejected")] and len(
        onboard.reported()
    ) == 1


def test_beside_a_person_who_is_known_a_ruled_out_spot_can_still_turn_out_to_be_another():
    known, beside = (60, 45, 0.9), (62, 45, lambda f: {0: 0.55, 2: 0.9}.get(f.index, 0))
    onboard = over(Several(known, beside), 40, 25, 40)
    assert [v.status for v in onboard.leads.all] == ["confirmed", "confirmed"] and len(onboard.reported()) == 2


def test_the_judge_gets_a_spot_the_closer_look_ruled_out_and_its_word_counts():
    judge = StandInJudge("person")
    eyes = Several((60, 45, lambda f: 0.65 if f.altitude > 26 else 0.4), threshold=0.62)
    onboard = over(eyes, 40, 25, judge=judge)
    [lead] = onboard.leads.all
    assert (
        judge.sheets == [1] and lead.status == "unsure" and "Second look" in lead.note and len(onboard.reported()) == 1
    )
    onboard = over(eyes, 40, 25, judge=StandInJudge("not a person"))
    assert [v.status for v in onboard.leads.all] == ["rejected"] and onboard.reported() == []


def test_a_rescue_sent_in_from_the_ground_takes_them_off_the_map_and_lets_the_drone_choose_again():
    onboard, events = far_flight(missing=3)
    say(onboard, "barn")
    until(onboard, events, "task")
    expected = onboard.search.map.weight.sum()
    assert onboard.rescue(1, "guard", 1) and onboard.task is None
    assert onboard.search.map.weight.sum() == pytest.approx(expected - 1)
    assert not onboard.rescue(1, "guard", 1)  # nobody of that name is missing any more
