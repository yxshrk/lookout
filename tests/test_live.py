"""The mission page's server: one flight at a time, streamed as events."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import blank_scene

pytest.importorskip("starlette")
pytest.importorskip("langgraph")
from starlette.testclient import TestClient  # noqa: E402

from lookout import models  # noqa: E402
from lookout.agent import loop  # noqa: E402
from lookout.agent.commanders import Commander, CommanderFailed  # noqa: E402
from lookout.agent.intel import FieldReport, Place  # noqa: E402
from lookout.aircraft import DroneSpec  # noqa: E402
from lookout.drone.onboard import Onboard  # noqa: E402
from lookout.missions.scenarios import Scenario  # noqa: E402
from lookout.simulator.scene import Placed  # noqa: E402
from lookout.web import live  # noqa: E402

START = {"mission": "test", "commander": "rules", "high": "colour", "low": "simulated", "judge": "none", "rate": 8}
MODELS = Path(__file__).parent.parent / "models.toml"


@pytest.fixture
def client(monkeypatch, tmp_path):
    scenario = Scenario(
        "test",
        "Test",
        blank_scene(400, 300, gsd=0.1, persons=[Placed(61.37, 41.93, 1.7, 0.5)]),
        (10.0, 10.0),
        (Place("barn", 270, 150, 310, 185),),
        "Find them at the barn.",
        (FieldReport(1, 0, "Police", "<b>Car</b> found."),),
        (),
        DroneSpec(battery_s=200),
        "nobody",
        no_fly=((150.0, 0.0, 200.0, 100.0),),
        satellite=np.full((150, 200, 3), 90, np.uint8),
        satellite_date="May",
    )
    offered = models.read(MODELS)
    monkeypatch.setattr(models, "read", lambda: offered)
    monkeypatch.setattr(live, "available", lambda: {"test": "Test"})
    monkeypatch.setattr(live, "load", lambda name: scenario)
    monkeypatch.setattr(live, "RATES", (8, 100))
    with TestClient(live.build_app(tmp_path), base_url="http://127.0.0.1") as client:
        yield client


def follow(client):
    with client.stream("GET", "/api/events") as stream:
        for line in stream.iter_lines():
            if line.startswith("event: over"):
                return
            if line.startswith("data: "):
                yield json.loads(line[6:])


def test_a_mission_streams_from_start_to_debrief_and_is_saved(client, tmp_path):
    assert client.post("/api/start", json={**START, "rate": 100}).status_code == 200
    events = list(follow(client))
    kinds = [e["kind"] for e in events]
    assert (
        kinds[0] == "start"
        and kinds[-1] == "debrief"
        and {"report", "decision", "task", "expect", "pose", "photo", "landed"} <= set(kinds)
    )
    assert [e["t"] for e in events] == sorted(e["t"] for e in events)
    assert "61.37" not in json.dumps(events[:-1])  # the truth only comes out at the end
    first = next(e for e in events if e["kind"] == "decision")
    assert first["on_ground"] and first["search"] == [
        {"person": "others", "place": "barn", "strength": "possible", "box": [270, 150, 310, 185]}
    ]
    assert events[-1]["people"][0]["x"] == 61.37 and events[-1]["false_alarms"] == len(events[-1]["wrong"])
    assert (
        client.get("/api/photos/000.jpg").content[:2] == b"\xff\xd8"
        and client.get("/api/photos/999.jpg").status_code == 404
    )
    for picture in ("map", "satellite"):
        assert client.get(f"/api/ground/{picture}.jpg").content[:2] == b"\xff\xd8"
    assert client.get("/api/ground/secret.jpg").status_code == 404
    wide = next(e for e in events if e["kind"] == "photo" and e["why"] == "wide")
    assert wide["cover"] and client.get(f"/api/photos/{wide['id']:03d}-cover.png").content[1:4] == b"PNG"
    for _ in range(50):
        if list(tmp_path.glob("*/events.json")):
            break
        time.sleep(0.05)
    [saved] = tmp_path.glob("*/events.json")
    assert json.loads(saved.read_text()) == events


def test_people_on_the_ground_can_report_and_call_it_back(client):
    client.post("/api/start", json=START)
    assert client.post("/api/report", json={"text": "  "}).status_code == 400
    assert client.post("/api/report", json={"text": "Noise at the barn"}).status_code == 200
    assert client.post("/api/recall", json={}).status_code == 200
    events = list(follow(client))
    assert any(e["kind"] == "report" and e["source"] == "You" for e in events)
    assert next(e for e in events if e["kind"] == "homeward")["reason"] == "called back by the team"
    assert client.post("/api/report", json={"text": "too late"}).status_code == 409


def test_bad_requests_and_other_websites_are_turned_away(client, monkeypatch):
    monkeypatch.setattr(
        "lookout.models.problem", lambda entry: "not trained yet" if entry["provider"] == "rfdetr" else None
    )
    assert client.post("/api/start", json={**START, "mission": "../secret"}).status_code == 400
    assert client.post("/api/start", json={**START, "commander": "x"}).status_code == 400
    assert client.post("/api/start", json={**START, "low": "rfdetr"}).status_code == 409  # known, but not ready
    assert (
        client.post("/api/start", content=json.dumps(START), headers={"content-type": "text/plain"}).status_code == 400
    )
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/..%2Flive.py").status_code == 404 and client.get("/live.py").status_code == 404
    assert client.get("/").status_code == 200 and client.get("/app.js").status_code == 200


def test_starting_again_replaces_the_flight(client):
    client.post("/api/start", json=START)
    assert client.post("/api/start", json={**START, "commander": "none", "rate": 100}).status_code == 200
    events = list(follow(client))
    assert events[0]["models"]["commander"].startswith("No agent") and not any(e["kind"] == "decision" for e in events)


def test_the_page_is_told_what_can_be_chosen_and_what_is_not_ready(client):
    choices = client.get("/api/choices").json()
    assert (
        set(choices["models"]) == {"commander", "high", "low", "judge"}
        and choices["models"]["commander"]["rules"]["problem"] is None
    )
    assert all(len(colour) == 3 for colour in choices["colours"].values())


def strictly(text):
    """JSON as a browser reads it: it knows no Infinity and no NaN."""
    return json.loads(text, parse_constant=lambda word: pytest.fail(f"{word} is not JSON"))


def test_a_flight_that_saw_nobody_still_shows_its_result(client):
    client.post("/api/start", json={**START, "rate": 100})
    client.post("/api/recall", json={})
    with client.stream("GET", "/api/events") as stream:
        events = [
            strictly(line[6:]) for line in stream.iter_lines() if line.startswith("data: {") and line != "data: {}"
        ]
    debrief = events[-1]
    assert debrief["kind"] == "debrief" and debrief["reports"] == debrief["found"] == 0
    assert debrief["people"][0]["nearest_m"] is None


class NamesTheHiker(Commander):
    """Puts one hiker on the list, and calls them safe once a report says so."""

    name = "names the hiker"

    def ask(self, instructions, message, answer_type):
        new = message.split("\nNEW\n")[1].split("\n\n")[0]
        line = {"person": "hiker", "how_many": 1, "wears": [], "status": None, "source": "0"}
        if "picked up" in new:
            line |= {"how_many": None, "status": "safe", "source": "2"}
        elif "hiker (1)" in message:
            line = None
        return answer_type(
            thought="",
            retract=[],
            people=[line] if line else [],
            targets=[],
            ground=[],
            cleared=[],
            **({"look_up": None} if "look_up" in answer_type.model_fields else {}),
        )


def test_a_report_sent_in_over_several_lines_becomes_one(client):
    client.post("/api/start", json=START)
    assert client.post("/api/report", json={"text": " Help!\n\nThey are in the barn. "}).status_code == 200
    client.post("/api/recall", json={})
    assert "Help! They are in the barn." in [e["text"] for e in follow(client) if e["kind"] == "report"]


@pytest.mark.parametrize("on_record", [True, False])
def test_a_rescue_typed_on_the_page_closes_the_case_only_if_it_is_marked_as_one(client, monkeypatch, on_record):
    monkeypatch.setattr(models, "commander", lambda entry, key: NamesTheHiker())
    client.post("/api/start", json=START)
    flight = client.app.state.station.flight
    until = time.time() + 20
    while flight.drone.t < 1 and time.time() < until:
        time.sleep(0.02)
    said = {"text": "We have picked up the hiker"}
    for wrong in (
        {"rescued": "postman", "how_many": 1},
        {"rescued": "hiker", "how_many": 2},
        {"rescued": "hiker"},
        {"rescued": "hiker", "how_many": 0},
    ):
        assert client.post("/api/report", json=said | wrong).status_code == 400
    assert (
        client.post("/api/report", json=said | ({"rescued": "hiker", "how_many": 1} if on_record else {})).status_code
        == 200
    )
    while not flight.onboard.search.case.roster.safe_calls and time.time() < until:
        time.sleep(0.02)
    client.post("/api/recall", json={})
    decisions = [e for e in follow(client) if e["kind"] == "decision"]
    assert decisions[0]["missing"] == [{"person": "hiker", "how_many": 1}]
    assert flight.onboard.search.case.roster.safe_calls[0] == ("hiker", "2", on_record)
    assert [p.status for p in flight.onboard.search.case.people] == ["safe" if on_record else "missing"]


class NamesTheHikerAndIsGone(NamesTheHiker):
    """Its connection breaks as soon as it has named the hiker."""

    def ask(self, instructions, message, answer_type):
        if "hiker (1)" in message:
            raise CommanderFailed("no signal")
        return super().ask(instructions, message, answer_type)


def test_a_rescue_marked_on_the_page_counts_whoever_is_in_command(client, monkeypatch):
    monkeypatch.setattr(loop, "MAX_FAILURES", 1)
    monkeypatch.setattr(models, "commander", lambda entry, key: NamesTheHikerAndIsGone())
    client.post("/api/start", json=START)
    flight = client.app.state.station.flight
    until = time.time() + 20
    while flight.drone.t < 1 and time.time() < until:
        time.sleep(0.02)
    assert any(e["kind"] == "handed_over" for e in flight.events)  # the keyword rules never say who is safe
    assert (
        client.post(
            "/api/report", json={"text": "We have picked up the hiker", "rescued": "hiker", "how_many": 1}
        ).status_code
        == 200
    )
    client.post("/api/recall", json={})
    [rescue] = [e for e in follow(client) if e["kind"] == "rescue"]
    assert (rescue["person"], rescue["how_many"], rescue["source"], rescue["missing"]) == ("hiker", 1, "2", [])
    assert [p.status for p in flight.onboard.search.case.people] == [
        "safe"
    ] and flight.onboard.search.case.roster.safe_calls == []


def test_a_flight_that_breaks_off_says_so_and_still_shows_its_result(client, monkeypatch):
    def broken(self):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(Onboard, "step", broken)
    client.post("/api/start", json={**START, "commander": "none"})
    events = list(follow(client))
    assert [e["why"] for e in events if e["kind"] == "crashed"] == ["RuntimeError: out of memory"] and events[-1][
        "kind"
    ] == "debrief"
    assert not any(e["kind"] == "landed" for e in events)


def broken(*_, **__):
    raise ZeroDivisionError("bug")


def test_a_model_that_breaks_hands_over_to_the_rules_and_an_agent_that_breaks_is_not_a_crash_of_the_flight(
    client, monkeypatch
):
    class Broken(Commander):
        name, ask = "broken", broken

    monkeypatch.setattr(models, "commander", lambda entry, key: Broken())
    client.post("/api/start", json={**START, "rate": 100})
    kinds = {e["kind"] for e in follow(client)}
    assert {"no_answer", "handed_over", "landed"} <= kinds and not kinds & {"agent_lost", "crashed"}
    monkeypatch.setattr(loop, "form", broken)
    client.post("/api/start", json={**START, "rate": 100})
    kinds = {e["kind"] for e in follow(client)}
    assert {"agent_lost", "landed"} <= kinds and "crashed" not in kinds


@pytest.mark.parametrize(
    "marked, claimed, right",
    [("man", "man", True), ("man", "Man", True), ("man", "old man", False), ("他", "nurse", False)],
)
def test_a_rescue_typed_on_the_page_is_of_exactly_the_people_who_were_marked(client, marked, claimed, right):
    client.post("/api/start", json=START)
    flight = client.app.state.station.flight
    flight.report("We have them", (marked, 1))
    number = max(r.id for r in flight.control.intel.reports)
    assert flight.onboard.search.case.roster.confirms(number, claimed, 1) == right
    client.post("/api/recall", json={})


def test_a_record_that_names_nobody_confirms_nobody():
    from lookout.missions.scenarios import in_records

    assert in_records({1: ("couple", 2)}, 1, "the old couple", 2)
    assert not in_records({1: ("he", 1)}, 1, "nurse", 1) and not in_records({}, 1, "nurse", 1)
