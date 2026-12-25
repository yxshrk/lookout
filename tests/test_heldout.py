"""The held-out missions: made by code, frozen before any flight, fair, and with a key that the case file takes
whole."""

import json
from functools import partial
from pathlib import Path

import pytest

from lookout.agent.commanders import KeyCommander
from lookout.geometry import inside
from lookout.missions import heldout
from lookout.missions.scenarios import in_records, rescue_records
from lookout.search.casefile import Casefile, answer_for
from lookout.search.places import place_names

ROOT = Path(__file__).parent.parent
SET = ROOT / "missions" / "heldout"
# written 2026-12-22, before any flight
FINGERPRINT = "1bc3281f65e8778364f054c09034b19d430fad46731d7375d41e2402c804d5b0"
MISSIONS = sorted(SET.glob("*.json"))
CHART = json.loads((ROOT / "missions/maps/canoas.json").read_text())
MAPPED = (ROOT / CHART["image"]).exists()


def test_the_set_is_the_one_frozen_before_any_flight():
    assert len(MISSIONS) == 50 and heldout.fingerprint(SET) == FINGERPRINT


@pytest.mark.skipif(not MAPPED, reason="the map has not been downloaded")
def test_the_set_comes_from_the_seeds_and_every_mission_is_fair():
    ground = heldout.ground(ROOT)
    for path in MISSIONS:
        mission = json.loads(path.read_text())
        assert heldout.make(mission["seed"], ground) == mission, f"{path.name} is not what its seed makes"
        assert heldout.problems(mission, ground) == [], path.name


def read_with_the_key(mission: dict) -> tuple[Casefile, list[str]]:
    """Every report in order, answered by the perfect reader through the same form and checks a model gets."""
    case = Casefile(mission["missing"], place_names(p["name"] for p in CHART["places"]))
    case.roster.confirms = partial(in_records, rescue_records(mission))
    reader = KeyCommander({0: mission["brief_key"], **{i: r["key"] for i, r in enumerate(mission["reports"], 1)}})
    case.sources.add_report(0, "Brief", mission["brief"])
    refused = []
    for number in range(len(mission["reports"]) + 1):
        if number:
            report = mission["reports"][number - 1]
            case.sources.add_report(number, report["source"], report["text"])
        answer = reader.ask(
            "", f'NEW\nReport {number}, x: "y"\n\nPEOPLE\n', answer_for(case, [p["name"] for p in CHART["places"]])
        )
        refused += case.apply(answer)
    return case, refused


@pytest.mark.parametrize("path", MISSIONS, ids=lambda p: p.stem)
def test_the_case_file_takes_the_whole_key_and_it_points_at_everyone_a_report_places(path):
    mission = json.loads(path.read_text())
    case, refused = read_with_the_key(mission)
    assert refused == []
    boxes = {p["name"]: p["box"] for p in CHART["places"]}
    for person in mission["people"]:
        aimed = [t for t in case.targets if t.person == person["group"]]
        assert person["mentioned"] == any(inside(boxes[t.place], person["x"], person["y"]) for t in aimed), person[
            "about"
        ]
        if not person["mentioned"]:
            assert person["group"] not in {p.name for p in case.people}
    assert all(p.status == "missing" for p in case.people if p.name in {q["group"] for q in mission["people"]})
    assert not any(inside(boxes[c.place], p["x"], p["y"]) for p in mission["people"] for c in case.cleared)


def test_the_set_is_what_was_planned():
    missions = [json.loads(p.read_text()) for p in MISSIONS]
    people = [p for m in missions for p in m["people"]]
    groups = [{p["group"]: p for p in m["people"]} for m in missions]
    assert all(3 <= len(m["people"]) <= 6 and 2 <= len(g) <= 4 for m, g in zip(missions, groups))
    assert 0.1 <= sum(not p["mentioned"] for g in groups for p in g.values()) / sum(map(len, groups)) <= 0.3
    assert len(people) > 200 and any(r.get("rescue") for m in missions for r in m["reports"])


def test_a_mission_without_a_key_gets_nothing_from_the_perfect_reader():
    case = Casefile(2, place_names(["barn"]))
    case.sources.add_report(0, "Brief", "Two people are missing.")
    answer = KeyCommander().ask(
        "", 'NEW\nReport 0, Brief: "Two people are missing."\n\nPEOPLE\n', answer_for(case, ["barn"])
    )
    assert (answer.people, answer.targets, answer.cleared, answer.retract) == ([], [], [], [])


@pytest.mark.skipif(not MAPPED, reason="the map has not been downloaded")
def test_a_held_out_mission_loads_from_its_own_folder_with_its_key():
    from lookout.missions.scenarios import available, load

    assert len(available(SET)) == 50
    s = load(MISSIONS[0].stem, SET)
    mission = json.loads(MISSIONS[0].read_text())
    assert len(s.scene.persons) == len(mission["people"]) and s.key[0] == mission["brief_key"]
    assert s.mentioned == tuple(p["mentioned"] for p in mission["people"]) and s.documents
