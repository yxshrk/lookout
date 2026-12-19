"""The two MCP servers, as any MCP client sees them."""

import asyncio
import json

import pytest
from conftest import blank_scene

pytest.importorskip("mcp.server.mcpserver")
from mcp import Client  # noqa: E402

from lookout.detect import SimulatedDetector  # noqa: E402
from lookout.drone_server import MissionControl, build_drone_server, build_intel_server  # noqa: E402
from lookout.intel import Document, FieldReport, Intel, Place  # noqa: E402
from lookout.onboard import Onboard  # noqa: E402
from lookout.scene import Target  # noqa: E402
from lookout.sim import Drone, DroneSpec  # noqa: E402


@pytest.fixture
def control():
    scene = blank_scene(gsd=0.05, persons=[Target(61.37, 41.93, 1.7, 0.5)])
    intel = Intel("Find them.", [Place("barn", 40, 30, 80, 60), Place("mill", 100, 5, 115, 20, "by the stream")], [Document("Notes", "Children: they hide.")],
                  [FieldReport(1, 0, "Police", "Car found."), FieldReport(2, 999, "Farmer", "Not yet sent.")])
    return MissionControl(Onboard(Drone(scene, DroneSpec(battery_s=120)), SimulatedDetector(scene)), intel)


def talk(server, *calls):
    async def go():
        async with Client(server) as client:
            return [await client.call_tool(name, args) for name, args in calls]
    return asyncio.run(go())


def test_orders_reach_the_drone_and_bad_ones_explain_themselves(control):
    good, bad, high, home, late = talk(
        build_drone_server(control), ("search", dict(place="barn")), ("search", dict(place="castle")),
        ("survey", dict(place="barn")), ("return_home", {}), ("search", dict(place="barn")))
    assert not good.is_error and "searching barn" in good.content[0].text
    assert bad.is_error and "no place called" in bad.content[0].text
    assert high.is_error and "no high-altitude model" in high.content[0].text
    assert not home.is_error and late.is_error and "going home" in late.content[0].text


def test_clues_change_what_places_are_worth(control):
    before, *_, after, _, dropped = [a.structured_content for a in talk(
        build_drone_server(control), ("situation", {}),
        ("add_clue", dict(report=1, place="mill", likely=True, trust="high")),
        ("add_clue", dict(report=1, place="barn", likely=False, trust="high")), ("situation", {}),
        ("drop_report", dict(report=1)), ("situation", {}))]
    worth = [{o["name"]: o["expected"] for o in s["options"]} for s in (before, after, dropped)]
    assert worth[1]["mill"] > 5 * worth[0]["mill"] and worth[1]["barn"] < worth[0]["barn"]
    assert worth[2] == pytest.approx(worth[0]) and len(after["clues"]) == 2 and dropped["clues"] == []
    assert after["options"][0]["name"] == "mill" and len(after["next_best"]) == 3


def test_a_clue_needs_a_real_place_and_a_known_kind_of_trust(control):
    for wrong in (dict(report=1, place="castle", likely=True, trust="high"), dict(report=1, place="barn", likely=True, trust="total")):
        assert talk(build_drone_server(control), ("add_clue", wrong))[0].is_error


def test_no_tool_returns_a_photo_or_the_answers(control):
    flight = talk(build_drone_server(control), ("situation", {}))[0]
    while not control.onboard.drone.landed:
        control.onboard.step()
    control.onboard.leads.clear()  # as if the detector had missed them
    after = talk(build_drone_server(control), ("situation", {}), ("wait_for_news", {}))
    intel = talk(build_intel_server(control.intel), ("brief", {}), ("list_places", {}), ("search_intel", dict(query="farmer sent car")))
    for answer in [flight, *after, *intel]:
        assert all(part.type == "text" for part in answer.content)
        text = json.dumps(answer.structured_content)
        assert "61.3" not in text and "41.9" not in text and "Not yet sent" not in text


def test_waiting_ends_at_the_latest_when_the_drone_lands(control):
    async def go():
        async with Client(build_drone_server(control)) as client:
            flight = asyncio.create_task(control.fly())
            news = [(await client.call_tool("wait_for_news", dict(longest_s=1e6))).structured_content]
            while not news[-1]["landed"]:
                news.append((await client.call_tool("wait_for_news", dict(longest_s=1e6))).structured_content)
            await flight
            return news
    news = asyncio.run(asyncio.wait_for(go(), 20))
    assert news[0]["reports"] == ["Report 1, Police, at 0 s: Car found."]
    assert "has landed" in news[-1]["events"][-1]
