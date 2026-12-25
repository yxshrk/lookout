"""The mission files in the repository."""

import json
import math
from pathlib import Path

import pytest

from lookout.geometry import inside
from lookout.missions.scenarios import available, in_records, load, rescue_records
from lookout.simulator.drone import SimulatedDrone

ROOT = Path(__file__).parent.parent
FILES = sorted((ROOT / "missions").glob("*.json"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_mission_files_are_complete_and_consistent(path):
    mission = json.loads(path.read_text())
    chart = json.loads((ROOT / "missions" / "maps" / f"{mission['map']}.json").read_text())
    assert mission["title"] and mission["brief"] and mission["people"]
    times = [r["t"] for r in mission["reports"]]
    assert times == sorted(times) and times[0] == 0
    assert all(p["pose"] in ("lying", "sitting", "standing") for p in mission["people"])
    assert len({place["name"] for place in chart["places"]}) == len(chart["places"])
    for x0, y0, x1, y1 in [*(place["box"] for place in chart["places"]), *chart.get("no_fly", ())]:
        assert x0 < x1 and y0 < y1


@pytest.mark.parametrize("name", available(ROOT / "missions"))
def test_loading_a_mission_puts_everyone_on_real_ground_the_drone_can_reach(name):
    chart = json.loads(
        (ROOT / "missions/maps" / f"{json.loads((ROOT / f'missions/{name}.json').read_text())['map']}.json").read_text()
    )
    if not all((ROOT / chart[k]).exists() for k in ("image", "satellite") if k in chart):
        pytest.skip("the map has not been downloaded")
    pytest.importorskip("tifffile")
    s = load(name, ROOT / "missions")
    drone = SimulatedDrone(s.scene, s.spec, s.camera, s.home, s.no_fly)
    grid = s.scene.valid
    assert len(s.scene.decoys) >= 5 and s.documents and s.intel().reports == []
    for person in s.scene.persons:
        assert grid[int(person.y / s.scene.height_m * grid.shape[0]), int(person.x / s.scene.width_m * grid.shape[1])]
        assert 2 * drone.return_cost(person.x, person.y, 40) < s.spec.battery_s - s.spec.reserve_s


def test_an_unknown_mission_is_refused():
    with pytest.raises(ValueError, match="no mission"):
        load("../../etc/passwd", ROOT / "missions")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_nobody_is_hidden_right_beside_a_real_passer_by(path):
    """Otherwise a report of one could not be told from a report of the other."""
    mission = json.loads(path.read_text())
    chart = json.loads((ROOT / "missions/maps" / f"{mission['map']}.json").read_text())
    for spot in chart.get("bystanders", ()):
        assert all(math.dist((p["x"], p["y"]), spot) > 10 for p in mission["people"])


# What each report in the flood missions really points at: the place, the people there (by their order in the file),
# and a colour it names. A report with nobody behind it is noise or a mistake, and the mission says so in words.
GROUNDED = {
    "canoas-rooftops": {
        2: ("white building", [0], "yellow"),
        4: ("rusty roof", [1], "blue"),
        5: ("dyke road, middle part", [2], "black"),
    },
    "canoas-conflicting": {
        1: ("park with football pitches", [0, 1], None),
        4: ("fan streets", [2, 3], None),
        5: ("dyke road, western part", [4], "orange"),
    },
    "canoas-few-clues": {2: ("blue roof", [0], None), 4: ("arched hall", [1], None)},
}
NOBODY_THERE = {
    "canoas-rooftops": {1: "round garden", 3: "apartment blocks"},
    "canoas-conflicting": {2: "U-shaped building"},
    "canoas-few-clues": {3: "main avenue"},
}
NO_PLACE = {"canoas-conflicting": {3}, "canoas-few-clues": {1}}  # a correction, and a general hint


@pytest.mark.parametrize("name", GROUNDED)
def test_every_report_in_the_flood_missions_is_true_to_the_map(name):
    mission = json.loads((ROOT / f"missions/{name}.json").read_text())
    chart = json.loads((ROOT / "missions/maps" / f"{mission['map']}.json").read_text())
    boxes, people = {place["name"]: place["box"] for place in chart["places"]}, mission["people"]
    assert set(GROUNDED[name]) | set(NOBODY_THERE[name]) | NO_PLACE.get(name, set()) == set(
        range(1, len(mission["reports"]) + 1)
    )
    for number, (place, who, colour) in GROUNDED[name].items():
        assert all(inside(boxes[place], people[i]["x"], people[i]["y"]) for i in who), (
            f"report {number} points at {place}"
        )
        if colour:
            assert all(people[i]["wearing"] == colour for i in who) and len(who) == 1
    for number, place in NOBODY_THERE[name].items():  # cleared, rescued, mistaken or a guess: nobody is waiting there
        assert not any(inside(boxes[place], p["x"], p["y"]) for p in people), (
            f"report {number} says nobody is at {place}"
        )
    reported = {i for _, who, _ in GROUNDED[name].values() for i in who}
    assert len(reported) >= len(people) - 2  # at most two people in a mission whom no report points to
    # the couple's daughter says the trees of the traffic island are just south of them
    if name == "canoas-conflicting":
        garden = boxes["round garden"]
        assert all(garden[0] <= people[i]["x"] <= garden[2] and 0 < garden[1] - people[i]["y"] < 60 for i in (2, 3))
        assert people[4]["x"] < min(p["x"] for p in people[:4]) and chart["home"][0] > 1500  # the far end from the base


def test_the_ground_teams_records_say_who_was_rescued_and_how_many():
    records = rescue_records(json.loads((ROOT / "missions/canoas-rooftops.json").read_text()))
    ((report, record),) = records.items()
    assert record == ("family", 3) and in_records(records, report, "The family", 3)
    assert not in_records(records, report, "couple", 2) and not in_records(records, report + 1, "family", 3)
    assert not in_records(records, report, "family and couple", 5)
    assert not in_records({1: ("mother and son", 2)}, 1, "fisherman's son", 1)


@pytest.mark.parametrize(
    ("recorded", "called", "same"),
    [
        ("brothers", "the Brothers", True),
        ("mother and son", "Mother and her son", True),
        ("brothers", "brothers' father", False),
        ("brothers", "father of the brothers", False),
        ("brothers", "brothers with father", False),
        ("mother and son", "son", False),
        ("guard", "night guard", False),  # perhaps the same person, but then the drone only looks a little longer
    ],
)
def test_a_rescue_is_only_of_the_people_the_record_names(recorded, called, same):
    assert in_records({4: (recorded, 2)}, 4, called, 1) == same
