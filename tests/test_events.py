"""The events of a flight: what is sent has the fields and types events.py says, and the page asks for nothing else."""

import ast
import asyncio
import math
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import blank_scene, checked
from live_page import needs_node, told

pytest.importorskip("starlette")
pytest.importorskip("langgraph")
from stand_in_judge import StandInJudge  # noqa: E402

from lookout import events, models  # noqa: E402
from lookout.agent.commanders import Commander  # noqa: E402
from lookout.agent.intel import FieldReport, Place  # noqa: E402
from lookout.aircraft import DroneSpec  # noqa: E402
from lookout.flight import Flight  # noqa: E402
from lookout.missions.scenarios import Scenario  # noqa: E402
from lookout.search.answer import Answer  # noqa: E402
from lookout.simulator.scene import Placed  # noqa: E402

ROOT = Path(__file__).parent.parent
SCRIPTS = {
    name: (ROOT / "src/lookout/web/page" / f"{name}.js").read_text() for name in ("story", "trace", "map", "app")
}
PAGE = "".join(SCRIPTS.values())
FIELDS = {kind: {"kind", "t", *event.__dataclass_fields__} for kind, event in events.KINDS.items()}


class Reader(Commander):
    """Names somebody, puts them in a part of a place, and calls them safe too early."""

    name = "reader"

    def ask(self, instructions, message, answer_type):
        nothing = dict(thought="", retract=[], people=[], targets=[], ground=[], cleared=[])
        look_up = {"look_up": None} if "look_up" in answer_type.model_fields else {}
        if "PEOPLE\nguard" in message:
            safe = dict(person="guard", how_many=None, wears=[], status="safe", source="1")
            return answer_type(**nothing | look_up | ({"people": [safe]} if "Visit V1 ended" in message else {}))
        guard = dict(person="guard", how_many=1, wears=["red"], status=None, source="0")
        target = dict(person="guard", place="barn", strength="likely", source="0", part="west", because="0")
        return answer_type(
            **nothing | look_up | {"people": [guard], "targets": [target], "cleared": [dict(place="shed", source="1")]}
        )


@pytest.fixture(scope="module")
def flown():
    """A short flight, and every event it sent."""
    people = [Placed(290 + 9 * i, 160, 1.7, 0.5) for i in range(5)]
    scenario = Scenario(
        "test",
        "Test",
        blank_scene(500, 300, gsd=0.1, persons=people),
        (10.0, 10.0),
        (Place("barn", 270, 100, 470, 185), Place("shed", 20, 200, 60, 240)),
        "Find the guard.",
        (FieldReport(1, 0, "Police", "The shed is empty."),),
        (),
        DroneSpec(battery_s=300),
        "nobody",
        missing=2,
        satellite=np.full((150, 250, 3), 90, np.uint8),
        satellite_date="May",
    )
    offered = models.read()
    chosen = {
        "commander": offered["commander"]["rules"],
        "high": offered["high"]["colour"],
        "low": offered["low"]["simulated"],
        "judge": offered["judge"]["none"],
    }
    sent, emit = [], Flight.emit
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "commander", lambda entry, key: Reader())
        patch.setattr(models, "judge", lambda entry: StandInJudge("person", floor=0.05))
        patch.setattr(Flight, "emit", lambda self, event: (sent.append(event), emit(self, event)))
        flight = Flight(scenario, chosen, math.inf)
        asyncio.run(flight.run())
    return flight, sent


def test_every_event_of_a_flight_has_the_fields_and_types_that_are_written_down(flown):
    flight, sent = flown
    for event in sent:
        checked(event)
    assert {e.kind for e in sent} >= {
        "start",
        "expect",
        "task",
        "pose",
        "photo",
        "visit",
        "homeward",
        "landed",
        "debrief",
        "report",
        "thinking",
        "decision",
        "safe_call",
        "judge_asked",
        "judged",
        "lead",
        "sighting",
    }
    assert all(set(e) <= FIELDS[e["kind"]] for e in flight.events)
    decision = next(e for e in flight.events if e["kind"] == "decision")
    assert decision["search"][0]["part"] == "west" and decision["missing"][0] == {"person": "guard", "how_many": 1}
    assert set(Answer.model_fields) <= FIELDS["decision"]


@needs_node
def test_the_page_tells_a_whole_flight(flown):
    flight, _ = flown
    said = told(flight.events)
    assert said["doing"][-1] == "Landed: Test" and "false alarm" in said["trace"][-1]
    assert not any("The guard: rescued" in entry for entry in said["trace"])  # the agent says so, and is refused
    assert any("refused 1 of 1 change" in entry for entry in said["trace"])


def test_an_event_with_a_field_that_is_not_written_down_cannot_be_sent():
    with pytest.raises(TypeError):
        events.Homeward(why="nothing left")


def test_the_page_reads_only_events_and_fields_that_exist():
    cases = re.split(r'(?=\bcase ")', PAGE)[1:]
    kinds, seen = [], set()
    for case in cases:
        named = re.findall(r'^case "(\w+)"', case)
        kinds += named
        body = case.split(":", 1)[1]
        if not body.strip():
            continue  # it shares its lines with the next one
        body = re.split(r"\n    default:|\n  }\n", body)[0]
        for kind in kinds:
            assert kind in events.KINDS, f"the page waits for {kind!r}, which nobody sends"
            wrong = set(re.findall(r"\be\.(\w+)", body)) - FIELDS[kind]
            assert not wrong, f"the page reads {wrong} of {kind!r}"
            seen.add(kind)
        kinds = []
    assert len(seen) > 20
    # the header of the page, from the first event
    [first] = re.findall(r"const e = events\[0\];(.*?)\n  };", PAGE, re.DOTALL)
    assert set(re.findall(r"\be\.(\w+)", first)) <= FIELDS["start"]
    assert set(re.findall(r"\bs(?:tate)?\.info\.(\w+)", PAGE)) <= FIELDS["start"]
    assert set(re.findall(r"state\.debrief\??\.(\w+)", PAGE)) <= FIELDS["debrief"]


def test_the_page_leaves_no_event_out():
    assert set(re.findall(r'\bcase "(\w+)"', SCRIPTS["story"])) == set(events.KINDS)


def test_the_parts_on_the_page_have_the_names_of_the_diagram():
    [names] = re.findall(r"const NAMES = {(.*?)};", SCRIPTS["story"], re.DOTALL)
    diagram = (ROOT / "docs/how-it-works.svg").read_text().lower()
    parts = re.findall(r'"([^"]+)"', names)
    assert len(parts) == 8 and [name for name in parts if name.lower() not in diagram] == []


def test_the_scripts_look_only_for_kinds_that_exist():
    for path in [*(ROOT / "experiments").rglob("*.py"), *(ROOT / "src/lookout/web").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Compare) and ast.unparse(node.left) in ("e['kind']", "event['kind']"):
                named = {n.value for n in ast.walk(node.comparators[0]) if isinstance(n, ast.Constant)}
                assert named <= set(events.KINDS), f"{path}: {named - set(events.KINDS)}"
