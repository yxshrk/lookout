"""The mission's MCP server, as any MCP client sees it."""

import asyncio
import json

import pytest
from conftest import blank_scene

pytest.importorskip("mcp.server.mcpserver")
from mcp import Client  # noqa: E402

from lookout.agent.drone_server import build_server  # noqa: E402
from lookout.agent.intel import Document, FieldReport, Intel, Place  # noqa: E402
from lookout.agent.mission_control import MissionControl  # noqa: E402
from lookout.aircraft import DroneSpec  # noqa: E402
from lookout.drone.onboard import Onboard  # noqa: E402
from lookout.simulator.detector import SimulatedDetector  # noqa: E402
from lookout.simulator.drone import SimulatedDrone  # noqa: E402
from lookout.simulator.scene import Placed  # noqa: E402

NOTHING = dict(thought="", retract=[], people=[], targets=[], ground=[], cleared=[])


@pytest.fixture
def control():
    scene = blank_scene(gsd=0.05, persons=[Placed(61.37, 41.93, 1.7, 0.5)])
    intel = Intel(
        "Find the two of them.",
        [Place("barn", 40, 30, 80, 60), Place("mill", 100, 5, 115, 20, "by the stream")],
        [Document("Notes", "Children: they hide.")],
        [FieldReport(1, 0, "Police", "Car found."), FieldReport(2, 999, "Farmer", "Not yet sent.")],
    )
    return MissionControl(
        Onboard(SimulatedDrone(scene, DroneSpec(battery_s=120)), SimulatedDetector(scene), missing=2), intel
    )


def talk(control, *calls, fly=False):
    async def go():
        async with Client(build_server(control)) as client:
            flight = asyncio.create_task(control.fly(agent=True))
            await asyncio.sleep(0)
            answers = [await client.call_tool(name, args) for name, args in calls]
            if fly:
                control.release()
                await flight
            flight.cancel()
            return answers

    return asyncio.run(asyncio.wait_for(go(), 30))


def test_the_first_news_is_everything_known_before_take_off(control):
    [news] = [a.structured_content for a in talk(control, ("wait_for_news", {}))]
    assert news["on_ground"] and not news["landed"] and news["new_reports"] == [0, 1]
    assert news["places"] == ["barn", "mill"] and news["reports"] == ["0", "1"] and news["sightings"] == []
    assert 'Report 1, Police: "Car found."' in news["message"] and "others (2), missing. No targets." in news["message"]
    assert "mill: by the stream" in news["message"]


def test_an_answer_changes_the_search_and_the_next_news_shows_it(control):
    answer = {
        **NOTHING,
        "people": [dict(person="driver", how_many=1, wears=["red"], status=None, source="1")],
        "targets": [dict(person="driver", place="South of mill", strength="likely", source="1")],
    }
    applied, news = [
        a.structured_content
        for a in talk(control, ("wait_for_news", {}), ("update_search", answer), ("wait_for_news", {}))[1:]
    ]
    assert applied == {"refused": [], "changed": True}
    assert "driver (1), missing, wears red. Targets: south of mill, likely (report 1)" in news["message"]
    assert "others (1), missing" in news["message"] and "south of mill:" in news["message"].split("PLACES")[1]
    assert control.onboard.search.map.share("driver", control.onboard.search.places.box("south of mill")) > 0.7


def test_the_agent_can_set_a_ground_reading_aside_and_reads_that_it_did(control):
    target = dict(person="others", place="barn", strength="likely", source="1")
    ground = dict(person="others", place="barn", reading="any", source="1")
    _, applied, news = [
        a.structured_content
        for a in talk(
            control,
            ("wait_for_news", {}),
            ("update_search", {**NOTHING, "targets": [target], "ground": [ground]}),
            ("wait_for_news", {}),
        )
    ]
    assert applied == {"refused": [], "changed": True} and news["visits"] == []
    assert "barn, likely (report 1), any ground (report 1)" in news["message"]


def test_what_cannot_be_used_is_refused_with_the_reason_and_changes_nothing(control):
    wrong = {
        **NOTHING,
        "retract": ["0", "7"],
        "cleared": [dict(place="castle", source="1")],
        "people": [
            dict(person="driver", how_many=3, wears=[], status=None, source="1"),
            dict(person="others", how_many=None, wears=[], status="safe", source="1"),
        ],
        "targets": [dict(person="nobody we know", place="barn", strength="likely", source="1")],
    }
    before = control.onboard.search.map.weight.copy()
    _, applied, news = [
        a.structured_content
        for a in talk(control, ("wait_for_news", {}), ("update_search", wrong), ("wait_for_news", {}))
    ]
    assert len(applied["refused"]) == 6 and (control.onboard.search.map.weight == before).all()
    assert "The brief cannot be taken back." in applied["refused"] and news["message"].count("Refused: ") == 6
    bad = talk(
        control,
        (
            "update_search",
            {**NOTHING, "targets": [dict(person="others", place="barn", strength="certain", source="1")]},
        ),
    )[0]
    assert bad.is_error  # a form that does not fit never reaches the search


def test_no_tool_returns_a_photo_the_answers_or_a_report_still_to_come(control):
    answer = {**NOTHING, "targets": [dict(person="others", place="barn", strength="likely", source="1")]}
    answers = talk(
        control,
        ("wait_for_news", {}),
        ("search_notes", dict(query="farmer sent car children")),
        ("update_search", answer),
        ("update_search", NOTHING),
        ("wait_for_news", {}),
        ("update_search", NOTHING),
        ("wait_for_news", {}),
        fly=True,
    )
    assert control.onboard.search.sightings and control.onboard.drone.landed
    for answer in answers:
        assert not answer.is_error and all(part.type == "text" for part in answer.content)
        text = json.dumps(answer.structured_content)
        assert "61.3" not in text and "41.9" not in text and "Not yet sent" not in text
    assert "Sighting S1" in json.dumps([a.structured_content for a in answers])


def test_a_report_that_came_before_anybody_listened_for_one_still_cuts_in(control):
    async def go():
        await control.wait()
        listening = asyncio.ensure_future(control.next_report())
        await asyncio.sleep(0.01)
        assert not listening.done()  # what the news has told already is not new
        control.add_report("You", "Check the barn")
        await asyncio.wait_for(listening, 1)
        await asyncio.wait_for(control.next_report(), 1)  # nobody has read it yet, so it is there for the next one too
        assert (await control.wait()).new_reports == [0, 3]  # no answer to the brief either

    asyncio.run(go())


def test_waiting_ends_at_the_latest_when_the_drone_lands(control):
    async def go():
        async with Client(build_server(control)) as client:
            flight = asyncio.create_task(control.fly(agent=True))
            news = [(await client.call_tool("wait_for_news", {})).structured_content]
            await client.call_tool("update_search", NOTHING)
            while not news[-1]["landed"]:
                news.append((await client.call_tool("wait_for_news", {})).structured_content)
            await flight
            return news

    news = asyncio.run(asyncio.wait_for(go(), 20))
    assert news[0]["on_ground"] and not news[-1]["on_ground"] and news[-1]["landed"]
    assert len(control.steps) == len(news) and control.steps[0]["answer"]["thought"] == ""


def test_a_verdict_that_comes_after_landing_still_counts_and_the_clock_waited_for_it():
    from stand_in_judge import StandInJudge
    from test_onboard import Cut

    scene = blank_scene(persons=[Placed(60, 45, 1.7, 0.5)], gsd=0.03)
    judge = StandInJudge("person", seconds=0.3)
    onboard = Onboard(SimulatedDrone(scene, DroneSpec(battery_s=120)), Cut(60, 45, lambda altitude: 0.35), judge=judge)
    control = MissionControl(onboard, Intel("Find them.", [Place("barn", 40, 30, 80, 60)], [], [], []))
    asyncio.run(control.fly())
    assert onboard.drone.landed and not onboard.judging and judge.sheets
    assert [lead.status for lead in onboard.leads.all] == ["unsure"] and len(onboard.reported()) == 1


def test_an_answer_before_any_news_is_refused_and_changes_nothing(control):
    person = {"person": "hiker", "how_many": 1, "wears": [], "status": None, "source": "0"}
    (early,) = talk(control, ("update_search", {**NOTHING, "people": [person]}))
    assert early.is_error and "wait_for_news" in early.content[0].text
    assert control.search.case.people == []
