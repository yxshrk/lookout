"""What the live page says about a flight is what happened, and no more."""

import pytest
from live_page import needs_node, told

pytest.importorskip("pydantic")
from lookout import events  # noqa: E402
from lookout.search.answer import Answer, Cleared, GroundReading, PersonChange, Target  # noqa: E402
from lookout.search.casefile import Casefile  # noqa: E402
from lookout.search.places import place_names  # noqa: E402

pytestmark = needs_node

BARN, SHED = [100, 100, 200, 200], [300, 100, 340, 140]
PLACES = [{"name": "barn", "box": BARN}, {"name": "Miller's shed", "box": SHED}]
START = {"kind": "start", "t": 0, "brief": "Find the guard.", "title": "Test", "places": PLACES, "area": [500, 300]}


def event(t: float, happened: events.Event) -> dict:
    return {"kind": happened.kind, "t": t, **happened.data()}


def visit(t: float, name: str, box: list[float]) -> dict:
    return event(t, events.Task(name, box, 33.0, 4, 0.5, 60.0, []))


def at(t: float, x: float, y: float) -> dict:
    return {"kind": "pose", "t": t, "x": x, "y": y, "altitude": 33, "battery": 500, "to_get_home": 30, "why": "search"}


def photo(t: float, number: int, x: float, y: float, why: str = "search", w: float = 40, h: float = 30) -> dict:
    return {"kind": "photo", "t": t, "id": number, "x": x, "y": y, "w": w, "h": h, "altitude": 33, "why": why,
            "sightings": [], "cover": {"water": 0.6, "trees": 0.4}}  # fmt: skip


def decision(answer: Answer, refused: list[str], search: list[dict]) -> dict:
    return {"kind": "decision", "t": 1, **answer.model_dump(), "refused": refused, "search": search, "missing": []}


def test_a_refused_line_is_never_told_as_done():
    case = Casefile(5, place_names(["barn", "Miller's shed"]))
    case.sources.add_report(0, "brief", "Find the guard.")
    case.sources.add_report(1, "Police", "The guard is in the barn.")
    good = Answer(
        thought="",
        retract=[],
        people=[PersonChange(person="guard", how_many=1, wears=[], status=None, source="1")],
        targets=[Target(person="guard", place="barn", strength="likely", source="1", part=None, because=None)],
        ground=[],
        cleared=[],
    )
    assert case.apply(good) == []
    bad = Answer(
        thought="",
        retract=["0", "7"],
        people=[
            PersonChange(person="guard", how_many=None, wears=[], status="safe", source="1"),
            PersonChange(person="cook", how_many=0, wears=[], status=None, source="1"),
        ],
        targets=[Target(person="guard", place="Miller's shed", strength="likely", source="7", part=None, because=None)],
        ground=[GroundReading(person="guard", place="Miller's shed", reading="any", source="1")],
        cleared=[Cleared(place="Miller's shed", source="7")],
    )
    refused = case.apply(bad)
    assert len(refused) == 7
    search = [{"person": "guard", "place": "barn", "box": BARN, "strength": "likely"}]
    said = told([START, decision(good, [], search), decision(bad, refused, search)])
    assert [len(lines) for lines in said["kept"][0].values()] == [0, 1, 1, 0, 0]
    assert [len(lines) for lines in said["kept"][1].values()] == [0, 0, 0, 0, 0]
    assert "Search barn for the guard" in said["trace"][1] and "checked, OK" in said["trace"][1]
    assert "Asks for changes that are refused" in said["trace"][2] and "refused 7 of 7 changes" in said["trace"][2]
    assert [row[1] for row in said["areas"]] == ["Barn"]  # and the shed is not crossed off


def test_ground_beside_a_place_is_not_taken_for_the_place():
    beside = [215, 120, 255, 150]
    flight = [START, visit(1, "ground around (235, 135) 35 m from barn", beside)]
    flight += [at(4, 180, 135), photo(5, 0, 180, 135)]  # on the way, over the barn itself
    flight += [at(8, 235, 135), photo(9, 1, 235, 135)]
    said = told(flight)
    assert [said["doing"][i] for i in (3, 5)] == ["Flying to: near barn", "Searching up close: near barn"]
    assert "Near barn" in said["trace"][1] and "Arrived" in said["trace"][1] and "0:09" in said["trace"][1]
    assert "2 photos, 1 on the way" in said["trace"][1]
    assert [row[1] for row in said["areas"]] == ["Near barn"]
    assert (
        "Near"
        not in told([START, visit(1, "ground around (215, 135) 15 m from barn", [190, 120, 240, 150])])["trace"][1]
    )


def test_the_table_says_how_much_of_an_area_each_model_has_covered():
    wide = photo(5, 0, 125, 150, why="wide", w=50, h=100)
    said = told([START, visit(1, "barn", BARN), wide, photo(9, 1, 150, 150, w=100, h=50)])
    [row] = said["areas"]
    assert row[:5] == ["1", "Barn", "anyone", "50%", "50%, 1 photo"]
    assert "60% water, 40% trees" in said["trace"][1]
