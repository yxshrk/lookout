"""The mission commander: reading reports, giving orders, and never holding up the drone."""

import asyncio
import json
import math
import time

import pytest
from conftest import blank_scene

pytest.importorskip("langgraph")
from lookout.agent import AgentStrategy, fly_mission  # noqa: E402
from lookout.detect import Detection  # noqa: E402
from lookout.drone_server import MissionControl  # noqa: E402
from lookout.intel import Document, FieldReport, Intel, Place  # noqa: E402
from lookout.onboard import Onboard  # noqa: E402
from lookout.planners import Decision, PlannerFailed, RulePlanner, describe  # noqa: E402
from lookout.scene import Target  # noqa: E402
from lookout.sim import Drone, DroneSpec  # noqa: E402

CARRY_ON = dict(thought="Fine as it is.", clues=[], drop=[], action="carry_on", side="in", place=None, query=None)


def clue(place, report=0, effect="more likely", trust="high", side="in"):
    return dict(report=report, side=side, place=place, effect=effect, trust=trust)


class Sharp:
    """Finds everyone in the photo, certainly."""

    def __init__(self, scene):
        self.scene = scene

    def detect(self, frame):
        return [Detection(*frame.to_pixel(p.x, p.y), p.w / frame.gsd, p.h / frame.gsd, 0.9)
                for p in self.scene.persons if frame.contains(p.x, p.y)]


class Scripted:
    """Gives prepared decisions in order, then carries on. Remembers every briefing."""

    name = "scripted"

    def __init__(self, *decisions, takes_s=0.0):
        self.decisions, self.takes_s, self.briefings = list(decisions), takes_s, []

    def decide(self, briefing):
        self.briefings.append(briefing)
        time.sleep(self.takes_s)
        step = self.decisions.pop(0) if self.decisions else {}
        if isinstance(step, Exception):
            raise step
        return Decision(**{**CARRY_ON, **step})


def fly(planner, reports=(), battery=200, rate=math.inf, people=((100, 20),), during=None, width=120):
    scene = blank_scene(width_m=width, gsd=0.05, persons=[Target(x, y, 1.7, 0.5) for x, y in people])
    intel = Intel("People are missing.", [Place("old bridge", 85, 5, 115, 35), Place("barn", 5, 55, 35, 85)],
                  [Document("Lost people", "Young children: they often hide under bushes.")],
                  [FieldReport(i, t, "Farmer", text) for i, (t, text) in enumerate(reports, 1)])
    events = []
    onboard = Onboard(Drone(scene, DroneSpec(battery_s=battery)), Sharp(scene))
    emit = lambda kind, **data: events.append((kind, onboard.drone.t, data))  # noqa: E731
    onboard.emit = emit
    control = MissionControl(onboard, intel, rate)

    async def go():
        jobs = [fly_mission(control, planner, emit)] + ([during(control)] if during else [])
        await asyncio.gather(*jobs)
    asyncio.run(go())
    assert onboard.drone.landed and onboard.drone.battery >= onboard.drone.spec.reserve_s - 1e-6
    return control, events


def photos(events, why=None):
    return [(t, d) for kind, t, d in events if kind == "photo" and why in (None, d["why"])]


def test_a_report_in_mid_flight_changes_where_the_drone_goes():
    _, events = fly(RulePlanner(), reports=[(0, "Smoke at the barn."), (40, "Someone is waving at the old bridge!")])
    before = [d for t, d in photos(events, "order") if t < 40]
    after = [d for t, d in photos(events, "order") if t > 40]
    assert before and all(d["x"] < 45 and d["y"] > 45 for d in before)
    assert after and all(d["x"] > 75 and d["y"] < 45 for d in after)
    assert after[0] and min(t for t, d in photos(events, "order") if t > 40) < 60


def test_the_rules_take_a_cancelled_report_back():
    planner, seen = RulePlanner(), []
    decide = planner.decide
    planner.decide = lambda b: seen.append(decide(b)) or seen[-1]
    fly(planner, reports=[(0, "People at the barn"), (30, "Ignore the barn, those were volunteers")])
    assert seen[0].action == "search" and seen[0].clues[0].effect == "more likely"
    cancelled = next(d for d in seen if d.clues and d.clues[0].effect == "less likely")
    assert cancelled.action == "carry_on"


def test_every_report_reaches_the_planner_once_as_news():
    planner = Scripted()
    fly(planner, reports=[(0, "one"), (30, "two"), (31, "three"), (90, "four")])
    news = [r for b in planner.briefings for r in b.new_reports]
    assert [r.split(": ")[1] for r in news] == ["one", "two", "three", "four"]
    assert len(planner.briefings[-1].reports) == 4


def test_the_drone_keeps_flying_while_the_agent_thinks():
    """At 40 times real time, a 1 s thought must cost about 1 s of flying: not 40, and not nothing."""
    planner = Scripted(takes_s=1.0)
    _, events = fly(planner, rate=40, battery=110, reports=[(0, "a"), (20, "b"), (40, "c"), (60, "d")])
    starts = [t for kind, t, _ in events if kind == "thinking"]
    ends = [t for kind, t, _ in events if kind == "decision"]
    planning, *flying = [b - a for a, b in zip(starts, ends)]
    assert planning == 0  # still on the ground
    assert len(flying) >= 3 and 1 <= sum(flying) <= 4 * len(flying)  # in whole steps of up to 2 s


def test_a_slow_agent_never_stops_the_drone():
    planner = Scripted(takes_s=0.4)
    started = time.time()
    control, events = fly(planner, rate=200, battery=60)
    assert photos(events) and time.time() - started < 10


def test_looking_things_up_comes_before_deciding_and_has_a_limit():
    ask = dict(action="look_up", query="where do children hide")
    planner = Scripted(ask, ask, ask)
    _, events = fly(planner)
    first, second, third = planner.briefings[:3]
    assert first.notes == [] and "under bushes" in second.notes[0] and len(third.notes) == 2
    assert first.may_look_up and not third.may_look_up
    assert sum(kind == "looked_up" for kind, _, _ in events) == 2


def test_the_first_plan_is_made_before_take_off():
    planner = Scripted(dict(action="search", place="barn"), takes_s=0.2)
    _, events = fly(planner, rate=100, battery=90, reports=[(0, "a")])
    assert photos(events)[0][1]["why"] == "order" and planner.briefings[0].situation["altitude_m"] == 0


def test_clues_reach_the_drone_and_steer_its_own_choice():
    planner = Scripted(dict(clues=[clue("old bridge")]))
    _, events = fly(planner, people=())
    _, first = photos(events, "own")[0]
    assert first["x"] > 60 and first["y"] < 60
    assert planner.briefings[1].situation["clues"][0]["place"] == "old bridge"


def test_a_clue_can_point_right_beside_a_place():
    planner = Scripted(dict(clues=[clue("barn", side="east of")], action="search", side="east of", place="barn"))
    _, events = fly(planner, people=())
    assert photos(events, "order") and "refused" not in planner.briefings[1].history[0]
    options = {o["name"]: o for o in planner.briefings[1].situation["options"]}
    assert options["east of barn"]["expected"] > options["barn"]["expected"]


def test_a_report_taken_back_no_longer_steers_the_drone():
    planner = Scripted(dict(clues=[clue("barn", report=1)]), dict(drop=[1]))
    _, events = fly(planner, reports=[(0, "I saw them at the barn"), (5, "I was wrong, sorry")], people=())
    worth = [next(o["expected"] for o in b.situation["options"] if o["name"] == "barn") for b in planner.briefings[:3]]
    assert worth[1] > 3 * worth[0] and worth[2] == pytest.approx(worth[0])
    assert "dropped report 1" in planner.briefings[2].history[1]


def test_an_order_the_drone_refuses_is_explained_to_the_planner():
    planner = Scripted(dict(action="search", place="castle"), dict(action="search"), dict(action="survey", place="barn"))
    _, events = fly(planner, reports=[(0, "a"), (20, "b"), (40, "c"), (60, "d")])
    told = [b.history[-1] for b in planner.briefings[1:4]]
    assert "refused: there is no place called" in told[0] and "needs a place" in told[1] and "no high-altitude model" in told[2]
    assert photos(events)


def test_a_failing_model_leaves_the_drone_searching_by_itself():
    planner = Scripted(*[PlannerFailed("no signal")] * 10)
    control, events = fly(planner, reports=[(t, "x") for t in range(0, 150, 10)])
    assert len(planner.briefings) == 3  # then it is no longer asked
    assert len(control.reports) == 1 and photos(events, "own")


def test_a_crashing_agent_is_reported_but_the_drone_still_lands():
    scene = blank_scene(gsd=0.05)
    control = MissionControl(Onboard(Drone(scene, DroneSpec(battery_s=100)), Sharp(scene)), Intel("x"))
    with pytest.raises(ZeroDivisionError):
        asyncio.run(fly_mission(control, Scripted(ZeroDivisionError("bug"))))
    assert control.onboard.drone.landed


def test_people_can_send_reports_and_call_the_drone_back_in_flight():
    planner = Scripted()

    async def during(control):
        while control.onboard.drone.t < 30:
            await asyncio.sleep(0.005)
        control.add_report("You", "Check the barn")
        while control.onboard.drone.t < 60:
            await asyncio.sleep(0.005)
        control.onboard.go_home("called back by the team")
    control, events = fly(planner, rate=100, during=during)
    assert any("Check the barn" in r for b in planner.briefings for r in b.new_reports)
    assert control.onboard.drone.t < 100 and control.onboard.homeward == "called back by the team"


def test_the_agent_never_sees_the_answers_or_reports_still_to_come():
    planner = Scripted(dict(action="look_up", query="secret tunnel farmer"))
    fly(planner, people=((61.37, 41.93),), reports=[(0, "hello"), (10_000, "secret tunnel")], battery=45)
    text = " ".join(describe(b) for b in planner.briefings) + json.dumps([b.situation for b in planner.briefings[:2]])
    assert "Report 0, the brief" in text
    assert "secret" not in text.replace('For "secret tunnel farmer"', "")
    assert "61.37" not in text and "41.93" not in text


def test_the_same_mission_twice_gives_the_same_result():
    runs = [fly(RulePlanner(), reports=[(0, "Smoke at the barn"), (50, "old bridge")]) for _ in range(2)]
    assert [d for _, d in photos(runs[0][1])] == [d for _, d in photos(runs[1][1])]


def test_it_runs_in_the_benchmark():
    scene = blank_scene(gsd=0.05, persons=[Target(30, 30, 1.7, 0.5)])
    for planner, name in ((None, "drone on its own"), (RulePlanner(), "agent (fixed rules)")):
        strategy = AgentStrategy(planner)
        assert strategy.name == name
        assert len(strategy.run(Drone(scene), Sharp(scene))) == 1
