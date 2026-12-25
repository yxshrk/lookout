"""The agent's loop: reading the news, keeping the search up to date, and never holding up the drone."""

import asyncio
import math
import time

import pytest
from conftest import blank_scene, checked

pytest.importorskip("langgraph")
from lookout.agent import loop, mission_control  # noqa: E402
from lookout.agent.commanders import CommanderFailed, RuleCommander  # noqa: E402
from lookout.agent.intel import Document, FieldReport, Intel, Place  # noqa: E402
from lookout.agent.loop import ASK_AGAIN_S, fly_mission  # noqa: E402
from lookout.agent.mission_control import MissionControl  # noqa: E402
from lookout.aircraft import DroneSpec  # noqa: E402
from lookout.drone.onboard import Onboard  # noqa: E402
from lookout.search.answer import Answer  # noqa: E402
from lookout.simulator.drone import SimulatedDrone  # noqa: E402
from lookout.simulator.scene import Placed  # noqa: E402
from lookout.vision.detect import Detection, Detector  # noqa: E402

NOTHING = dict(thought="Nothing to change.", retract=[], people=[], targets=[], ground=[], cleared=[])
PLACES = {"old bridge": (85, 5, 115, 35), "barn": (5, 55, 35, 85)}
FAR = {"old bridge": (500, 20, 540, 60), "barn": (20, 300, 60, 340)}


def person(name="guard", how_many=1, wears=(), status=None, source="0"):
    return dict(person=name, how_many=how_many, wears=list(wears), status=status, source=source)


def target(place, who="guard", source="0", strength="likely"):
    return dict(person=who, place=place, strength=strength, source=source)


class Sharp(Detector):
    """Finds everyone in the photo, certainly."""

    def __init__(self, scene):
        self.scene = scene

    def detect(self, frame, lowest=None):
        return [
            Detection(*frame.to_pixel(p.x, p.y), p.w / frame.gsd, p.h / frame.gsd, 0.9)
            for p in self.scene.persons
            if frame.contains(p.x, p.y)
        ]


class Scripted:
    """Gives prepared answers in order, then changes nothing. Remembers everything it was asked."""

    name = "scripted"

    def __init__(self, *answers, takes_s=0.0):
        self.answers, self.takes_s, self.asked, self.forms = list(answers), takes_s, [], []

    def ask(self, instructions, message, answer_type):
        self.asked.append(message)
        self.forms.append(answer_type)
        time.sleep(self.takes_s)
        step = self.answers.pop(0) if self.answers else {}
        if isinstance(step, Exception):
            raise step
        if step.pop("unchecked", False):  # what a model without a strict form might send
            return Answer(**{**NOTHING, **step})
        look_up = {"look_up": step.get("look_up")} if "look_up" in answer_type.model_fields else {}
        return answer_type(**{**NOTHING, **{k: v for k, v in step.items() if k != "look_up"}, **look_up})


def fly(
    commander,
    reports=(),
    battery=200,
    rate=math.inf,
    people=((100, 20),),
    during=None,
    far=False,
    missing=1,
    answer_s=None,
):
    places = FAR if far else PLACES
    scene = (
        blank_scene(600, 400, gsd=0.1, persons=[Placed(x, y, 1.7, 0.5) for x, y in people])
        if far
        else blank_scene(gsd=0.05, persons=[Placed(x, y, 1.7, 0.5) for x, y in people])
    )
    intel = Intel(
        "People are missing.",
        [Place(name, *box) for name, box in places.items()],
        [Document("Lost people", "Young children: they often hide under bushes.")],
        [FieldReport(i, t, "Farmer", text) for i, (t, text) in enumerate(reports, 1)],
    )
    events = []
    onboard = Onboard(SimulatedDrone(scene, DroneSpec(battery_s=battery), home=(10, 10)), Sharp(scene), missing=missing)

    def emit(event):
        kind, data = checked(event)
        events.append((kind, onboard.drone.t, data))

    onboard.emit = emit
    control = MissionControl(onboard, intel, rate, answer_s)

    async def go():
        jobs = [fly_mission(control, commander, emit)] + ([during(control, events)] if during else [])
        await asyncio.gather(*jobs)

    asyncio.run(asyncio.wait_for(go(), 60))
    assert onboard.drone.landed and onboard.drone.battery >= onboard.drone.spec.reserve_s - 1e-6
    return control, events


def photos(events, why=None):
    return [(t, d) for kind, t, d in events if kind == "photo" and why in (None, d["why"])]


def at(box, d, margin=25):
    return box[0] - margin <= d["x"] <= box[2] + margin and box[1] - margin <= d["y"] <= box[3] + margin


def new(message):
    return message.split("\nNEW\n")[1].split("\n\n")[0]


def test_a_report_in_mid_flight_changes_where_the_drone_goes():
    _, events = fly(
        RuleCommander(),
        far=True,
        battery=300,
        reports=[(0, "Smoke at the barn."), (60, "Someone is waving at the old bridge!")],
    )
    before = [d for t, d in photos(events, "own") if t < 60]
    told = next(t for kind, t, d in events if kind == "decision" and d["targets"] and t >= 60)
    after = [d for t, d in photos(events, "own") if t > told][:3]
    assert before and all(at(FAR["barn"], d, 60) for d in before[:3])
    assert told < 65 and after and all(at(FAR["old bridge"], d, 60) for d in after)


def test_the_agent_has_three_tools_and_none_of_them_flies_the_drone():
    from mcp import Client

    from lookout.agent.drone_server import build_server

    control = MissionControl(Onboard(SimulatedDrone(blank_scene(gsd=0.05)), Sharp(blank_scene(gsd=0.05))), Intel("x"))

    async def names():
        async with Client(build_server(control)) as client:
            return sorted(tool.name for tool in (await client.list_tools()).tools)

    assert asyncio.run(names()) == ["search_notes", "update_search", "wait_for_news"]


def test_every_report_reaches_the_agent_once_as_news():
    commander = Scripted()
    fly(commander, reports=[(0, "one"), (30, "two"), (31, "three"), (90, "four")])
    news = [
        line.split('"')[1]
        for message in commander.asked
        for line in new(message).splitlines()
        if line.startswith("Report")
    ]
    assert news == ["People are missing.", "one", "two", "three", "four"]
    assert commander.asked[-1].count("Farmer") == 4


def test_the_drone_keeps_flying_while_the_agent_thinks():
    """At 40 times real time, a 1 s thought must cost about 1 s of flying: not 40, and not nothing."""
    commander = Scripted(takes_s=1.0)
    _, events = fly(commander, rate=40, battery=110, reports=[(0, "a"), (20, "b"), (40, "c"), (60, "d")])
    starts = [t for kind, t, _ in events if kind == "thinking"]
    ends = [(t, d["on_ground"]) for kind, t, d in events if kind == "decision"]
    flying = [end - start for start, (end, on_ground) in zip(starts, ends) if not on_ground]
    assert starts[0] == 0 and ends[0][1]  # the first plan is made on the ground
    assert len(flying) >= 3 and 1 <= sum(flying) <= 4 * len(flying)  # in whole steps of up to 2 s


def test_a_slow_agent_never_stops_the_drone():
    commander = Scripted(takes_s=0.4)
    started = time.time()
    control, events = fly(commander, rate=200, battery=60)
    assert photos(events) and time.time() - started < 10


def test_before_take_off_it_can_look_things_up_and_sees_what_its_answer_changed():
    ask = dict(look_up="where do children hide")
    commander = Scripted(
        ask, ask, dict(people=[person()], targets=[target("barn")]), dict(targets=[target("old bridge")])
    )
    _, events = fly(commander, people=())
    first, second, third, fourth, fifth = commander.asked[:5]
    assert "under bushes" not in first and "under bushes" in second and third.count("under bushes") == 2
    assert (
        "look_up" in commander.forms[1].model_fields and "look_up" not in commander.forms[2].model_fields
    )  # two per step
    assert "under bushes" not in fourth and "guard (1), missing. Targets: barn, likely (report 0)" in fourth
    assert "old bridge, likely (report 0)" in fifth
    assert sum(kind == "looked_up" for kind, _, _ in events) == 2
    decisions = [(t, d["on_ground"]) for kind, t, d in events if kind == "decision"]
    assert [on_ground for _, on_ground in decisions[:3]] == [True, True, True] and min(t for t, _ in photos(events)) > 0


def test_the_drone_takes_off_once_an_answer_changes_nothing_or_after_four():
    commander = Scripted()
    _, events = fly(commander, people=(), battery=60)
    assert (
        len(commander.asked) == 1 and "It takes off when you answer with nothing more to change." in commander.asked[0]
    )
    restless = Scripted(*[dict(targets=[target(place, "others")]) for place in ("barn", "old bridge") * 5])
    _, events = fly(restless, people=(), battery=60)
    assert sum(message.startswith("The drone is still on the ground.") for message in restless.asked) == 4


def test_notes_cannot_be_searched_in_the_air():
    from mcp import Client

    from lookout.agent.drone_server import build_server

    scene = blank_scene(gsd=0.05)
    control = MissionControl(
        Onboard(SimulatedDrone(scene, DroneSpec(battery_s=60)), Sharp(scene)),
        Intel("x", documents=[Document("Notes", "Children hide.")]),
    )

    async def go():
        async with Client(build_server(control)) as client:
            before = await client.call_tool("search_notes", dict(query="children"))
            control.release()
            return before, await client.call_tool("search_notes", dict(query="children"))

    before, after = asyncio.run(go())
    assert not before.is_error and "Children hide." in str(before.structured_content)
    assert after.is_error and "before take-off" in after.content[0].text


def test_targets_reach_the_drone_and_steer_its_own_choice():
    commander = Scripted(dict(people=[person()], targets=[target("old bridge")]))
    _, events = fly(commander, people=())
    assert at(PLACES["old bridge"], photos(events, "own")[0][1])
    assert "guard (1), missing. Targets: old bridge, likely (report 0)" in commander.asked[1]


def test_a_target_can_be_right_beside_a_place():
    commander = Scripted(dict(people=[person()], targets=[target("east of barn")]))
    _, events = fly(commander, people=())
    first = photos(events, "own")[0][1]
    assert 35 <= first["x"] <= 75 and 50 <= first["y"] <= 90
    assert "east of barn" in commander.asked[1].split("\nPLACES\n")[1]  # ground in use is described like a place


def test_a_report_taken_back_no_longer_steers_the_drone():
    commander = Scripted(dict(people=[person()], targets=[target("barn", source="1")]), {}, dict(retract=["1"]))
    control, events = fly(
        commander,
        far=True,
        battery=300,
        people=(),
        reports=[(0, "I saw them at the barn"), (70, "I was wrong, sorry"), (100, "Any news?")],
    )
    share = control.onboard.search.map.share("guard", FAR["barn"])
    assert share < 0.05 and "guard (1), missing. No targets." in commander.asked[-1]
    assert '1, Farmer: "I saw them at the barn"   (taken back)' in commander.asked[-1]
    dropped = next(t for kind, t, d in events if kind == "decision" and d["retract"])
    assert [d for t, d in photos(events, "own") if t < dropped] and not any(
        at(FAR["barn"], d, 0) for t, d in photos(events, "own") if t > dropped + 5
    )


def test_lines_the_search_cannot_use_come_back_once_with_the_reason():
    wrong = dict(unchecked=True, targets=[target("castle", "others"), target("barn", "others", source="7")])
    commander = Scripted({}, wrong, dict(wrong), dict(wrong))
    control, events = fly(commander, reports=[(30, "news")], people=())
    air = [message for message in commander.asked if not message.startswith("The drone is still")]
    assert len(air) == 2  # the report, then one step to correct the refused lines, and no third: that would be a loop
    assert (
        "Refused: Target for 'others' at 'castle' refused" in air[1] and "there is no report or sighting '7'" in air[1]
    )
    assert control.onboard.search.case.targets == [] and next(
        d for kind, _, d in events if kind == "decision" and d["refused"]
    )


def test_a_sighting_that_may_be_one_of_the_missing_is_worth_a_step():
    commander = Scripted(dict(people=[person()], targets=[target("old bridge")]))
    control, events = fly(commander)
    [sighting] = [d for kind, _, d in events if kind == "sighting"]
    assert sighting["likely"]["guard"] >= 0.25
    told = next(message for message in commander.asked if "Sighting S1" in new(message))
    # words, no coordinates
    assert "one person, in old bridge" in told and "likely to be guard" in told and "100," not in new(told)
    form = commander.forms[commander.asked.index(told)]
    assert form(**{**NOTHING, "retract": ["S1"]}) and pytest.raises(ValueError, form, **{**NOTHING, "retract": ["S2"]})
    # only people on the ground can say who it is
    assert [p.status for p in control.onboard.search.case.people] == ["missing"]


def test_the_end_of_a_visit_to_a_target_is_worth_a_step_also_when_nobody_was_seen():
    commander = Scripted(dict(people=[person()], targets=[target("barn")]))
    _, events = fly(commander, far=True, battery=300, people=())
    told = next(message for message in commander.asked if "Visit V1 ended: barn" in new(message))
    assert "nobody seen" in new(told) and "% searched" in new(told)
    ended = next(t for kind, t, _ in events if kind == "visit")
    assert any(kind == "thinking" and ended <= t < ended + 3 for kind, t, _ in events)


def test_a_new_report_cuts_into_a_thought_about_anything_else():
    commander = Scripted(dict(people=[person()], targets=[target("old bridge")]), {}, takes_s=0.5)

    async def during(control, events):
        while not any(kind == "thinking" and t > 0 for kind, t, _ in events):
            await asyncio.sleep(0.005)
        control.add_report("You", "Check the barn")

    _, events = fly(commander, rate=40, during=during)
    kinds = [kind for kind, _, _ in events]
    assert "dropped" in kinds
    again = commander.asked[[i for i, message in enumerate(commander.asked) if "Sighting S1" in new(message)][-1]]
    assert "Check the barn" in new(again) and "Sighting S1" in new(again)  # the news of the dropped step is not lost
    assert kinds.index("dropped") < len(kinds) - kinds[::-1].index("decision") - 1


def test_when_a_model_stops_answering_the_keyword_rules_read_on():
    commander = Scripted(dict(people=[person()], targets=[target("barn")]), {}, *[CommanderFailed("no signal")] * 40)
    said = {10: "Somebody waved from the old bridge"}  # arrives while the model is failing
    control, events = fly(commander, people=(), missing=2, reports=[(t, said.get(t, "x")) for t in range(10, 150, 10)])
    kinds = [kind for kind, _, _ in events]
    over = kinds.index("handed_over")
    assert kinds.count("handed_over") == 1 and "handed_back" not in kinds
    assert kinds[:over].count("no_answer") == 1  # at once, while the model goes on being asked
    tries = [t for kind, t, _ in events if kind == "thinking" and t > 0]
    assert len(tries) > 6 and tries[1] - tries[0] < 2  # a second time at once, and later on again and again
    assert {(t.person, t.place) for t in control.onboard.search.case.targets} == {
        ("guard", "barn"),
        ("others", "old bridge"),
    }
    assert "decision" in kinds[over:] and photos(events, "own")


def test_a_report_waits_for_one_unanswered_try_and_then_the_rules_read_it():
    commander = Scripted({}, *[CommanderFailed("it timed out")] * 20)
    # nothing else happens after it
    control, events = fly(commander, people=(), battery=300, reports=[(10, "Somebody at the old bridge")])
    kinds = [kind for kind, _, _ in events]
    told = kinds.index("report")
    read = next(i for i, (kind, _, d) in enumerate(events) if kind == "decision" and d["targets"])
    assert [k for k in kinds[told:read] if k in ("thinking", "no_answer", "handed_over")] == [
        "thinking",
        "no_answer",
        "handed_over",
    ]
    assert [t.place for t in control.onboard.search.case.targets] == ["old bridge"] and events[read][1] < 15
    asked = [t for kind, t, _ in events if kind == "thinking" and t > 0]
    # less often after three steps
    assert len(asked) >= 8 and asked[5] < 50 and all(b - a >= ASK_AGAIN_S for a, b in zip(asked[5:], asked[6:]))


def test_a_model_that_went_quiet_with_nothing_to_read_does_not_hold_up_the_next_report():
    commander = Scripted(dict(people=[person()], targets=[target("barn")]), {}, *[CommanderFailed("it timed out")] * 40)
    _, events = fly(commander, far=True, people=(), battery=300, reports=[(120, "Somebody at the old bridge")])
    kinds = [kind for kind, _, _ in events]
    told = kinds.index("report")
    read = kinds.index("decision", told)
    assert "no_answer" in kinds[:told] and "thinking" not in kinds[told:read]  # it failed on a visit
    assert [t["place"] for t in events[read][2]["targets"]] == ["old bridge"]


def test_the_rules_take_over_after_any_error_and_not_only_the_expected_ones(caplog):
    commander = Scripted({}, *[ValueError("an answer nobody foresaw")] * 40)
    _, events = fly(commander, far=True, people=(), battery=300, reports=[(120, "Somebody at the old bridge")])
    kinds = [kind for kind, _, _ in events]
    assert "handed_over" in kinds and "agent_lost" not in kinds
    assert [t["place"] for kind, t, d in events if kind == "decision" and t >= 120 for t in d["targets"]] == [
        "old bridge"
    ]
    assert {d["why"] for kind, _, d in events if kind == "no_answer"} == {"ValueError: an answer nobody foresaw"}
    assert "Traceback" in caplog.text  # a fault in the code must not go unnoticed


def test_a_try_that_fails_once_leaves_the_model_in_command():
    named = dict(people=[person()], targets=[target("old bridge", source="1")])
    commander = Scripted({}, CommanderFailed("it timed out"), named)
    control, events = fly(commander, people=(), reports=[(10, "Smoke at the barn"), (60, "Any news?")])
    kinds = [kind for kind, _, _ in events if kind in ("handed_over", "handed_back")]
    assert kinds == ["handed_over", "handed_back"] and "Smoke at the barn" in new(commander.asked[2])
    assert "guard (1), missing. Targets: old bridge, likely (report 1)" in commander.asked[3] and "Any news?" in new(
        commander.asked[3]
    )
    assert not any("report names" in d["thought"] for kind, t, d in events if kind == "decision" and t >= 60)


def test_a_slow_model_that_does_answer_never_brings_in_the_rules():
    commander = Scripted(takes_s=1.0)
    control, events = fly(commander, people=(), rate=40, reports=[(t, "Smoke at the barn") for t in range(5, 90, 12)])
    assert (
        not {kind for kind, _, _ in events} & {"handed_over", "handed_back", "no_answer"}
        and control.onboard.search.case.targets == []
    )


def test_the_drone_takes_off_on_time_while_an_answer_is_awaited(monkeypatch):
    monkeypatch.setattr(mission_control, "GROUND_S", 0.3)
    up = []

    async def during(control, events):
        while control.onboard.drone.t == 0:
            await asyncio.sleep(0.01)
        up.append([kind for kind, _, _ in events if kind in ("thinking", "no_answer", "decision")])

    stalled = Unplugged(-1, math.inf, takes_s=1.0)
    control, _ = fly(stalled, people=(), during=during, reports=[(0, "Look at the barn")])
    assert [t.place for t in control.onboard.search.case.targets] == ["barn"]
    slow = Scripted(dict(people=[person()], targets=[target("old bridge")]), takes_s=1.0)
    control, events = fly(slow, people=(), during=during)
    # its plan still counts when it comes
    assert [t.place for t in control.onboard.search.case.targets] == ["old bridge"]
    assert up == [["thinking"], ["thinking"]] and not any(kind == "handed_over" for kind, _, _ in events)


def test_what_it_wanted_to_look_up_when_the_drone_took_off_is_left(monkeypatch):
    monkeypatch.setattr(mission_control, "GROUND_S", 0.2)
    ask = dict(look_up="where do children hide")
    commander = Scripted(ask, ask, takes_s=0.5)
    _, events = fly(commander, people=())
    assert "look_up" in commander.forms[0].model_fields and "look_up" not in commander.forms[1].model_fields
    assert "Not possible: the notes can only be searched before take-off" in commander.asked[1]


class Unplugged(Scripted):
    """A model whose connection is down from one moment of the flight to another. Each try then takes `takes_s`."""

    def __init__(self, down, up, *answers, takes_s=0.0):
        super().__init__(*answers)
        self.down, self.up, self.stalls_s, self.control, self.times = down, up, takes_s, None, []

    async def watch(self, control, events):
        self.control = control

    def ask(self, instructions, message, answer_type):
        now = self.control.onboard.drone.t if self.control else 0.0
        self.times.append(now)
        if self.down <= now < self.up:
            self.asked.append(message)
            time.sleep(self.stalls_s)
            raise CommanderFailed("no signal")
        return super().ask(instructions, message, answer_type)


def test_a_model_whose_connection_comes_back_is_in_command_again_and_reads_what_it_missed():
    back = dict(people=[person()], targets=[target("old bridge", source="2")])
    commander = Unplugged(10, 50, {}, back)
    control, events = fly(
        commander,
        people=(),
        battery=300,
        during=commander.watch,
        reports=[(10, "Smoke at the barn"), (48, "The guard went to the old bridge"), (200, "Any news?")],
    )
    when = {kind: t for kind, t, _ in reversed(events) if kind in ("handed_over", "handed_back")}
    assert when["handed_over"] < 15 and 50 <= when["handed_back"] <= 50 + ASK_AGAIN_S + 5
    [first] = [
        message
        for message, t in zip(commander.asked, commander.times)
        if t == min(t for t in commander.times if t >= 50)
    ]
    # the rules have read them, it has not
    assert "Smoke at the barn" in new(first) and "The guard went to the old bridge" in new(first)
    assert ("guard", "old bridge", "2") in {(t.person, t.place, t.source) for t in control.onboard.search.case.targets}
    after = [message for message, t in zip(commander.asked, commander.times) if t >= 200]
    assert "Any news?" in new(after[0]) and "Smoke at the barn" not in new(after[0])
    assert not any(
        "report names" in d["thought"] for kind, t, d in events if kind == "decision" and t > when["handed_back"]
    )


def test_a_dead_model_never_keeps_a_report_waiting_for_the_rules():
    commander = Unplugged(5, math.inf, takes_s=0.5)
    said = {60: "Look at the barn", 100: "Look at the old bridge"}

    async def during(control, events):
        commander.control = control
        while (
            not (any(kind == "handed_over" for kind, _, _ in events) and events[-1][0] == "thinking")
            and not control.onboard.drone.landed
        ):
            await asyncio.sleep(0.005)
        control.add_report("You", "Somebody is south of the barn")  # in the middle of a try

    control, events = fly(
        commander, people=(), battery=300, rate=100, during=during, reports=[(10, "x"), *said.items()]
    )
    kinds = [kind for kind, _, _ in events]
    over, arrived = kinds.index("handed_over"), [i for i, kind in enumerate(kinds) if kind == "report"]
    typed = next(i for i in arrived if events[i][2]["source"] == "You")
    assert kinds[typed + 1] == "dropped"
    for i in [i for i in arrived if i > over]:
        tries = [kind for kind in kinds[i : kinds.index("decision", i)] if kind in ("thinking", "dropped", "no_answer")]
        # it never waits for a whole try: one that had just begun is dropped for it, one that was ending has ended
        assert tries in ([], ["dropped"], ["thinking", "dropped"], ["no_answer"])
    assert "thinking" in kinds[over:] and "handed_back" not in kinds and control.onboard.drone.landed
    assert {t.place for t in control.onboard.search.case.targets} == {"barn", "old bridge"}


def test_a_model_that_never_answers_still_leaves_a_flight_that_reads_its_reports():
    commander = Scripted(*[CommanderFailed("no signal")] * 40)
    control, events = fly(commander, people=(), reports=[(0, "Look at the barn"), (60, "Now the old bridge")])
    before = [t for kind, t, _ in events if kind == "no_answer" and t == 0]
    # three steps on the ground, and then it takes off with the rules
    assert len(before) == 6 and control.onboard.drone.landed
    assert {t.place for t in control.onboard.search.case.targets} == {"barn", "old bridge"}


def test_time_a_model_wastes_on_the_ground_does_not_put_off_the_next_try(monkeypatch):
    monkeypatch.setattr(loop, "ASK_AGAIN_S", 10.0)
    monkeypatch.setattr(loop, "MAX_FAILURES", 1)
    commander = Unplugged(-1, 5, takes_s=2.0)  # two tries, 4 s in which nothing flies
    _, events = fly(commander, people=(), battery=60, during=commander.watch, reports=[(0, "Look at the barn")])
    assert 10 <= next(t for kind, t, _ in events if kind == "handed_back") < 14


def test_a_model_that_fails_now_and_then_is_back_with_every_answer():
    down = CommanderFailed("no signal")
    commander = Scripted({}, down, down, down, down, {}, down, down, down, down, {})
    _, events = fly(commander, people=(), reports=[(t, "x") for t in range(10, 150, 10)])
    assert [kind for kind, _, _ in events if kind.startswith("handed")] == ["handed_over", "handed_back"] * 2 and len(
        commander.asked
    ) > 11


def broken(*_, **__):
    raise ZeroDivisionError("bug")


def test_a_fault_in_the_agents_own_loop_is_reported_but_the_drone_still_lands(monkeypatch):
    monkeypatch.setattr(loop, "form", broken)
    scene = blank_scene(gsd=0.05)
    control = MissionControl(Onboard(SimulatedDrone(scene, DroneSpec(battery_s=100)), Sharp(scene)), Intel("x"))
    with pytest.raises(ZeroDivisionError):
        asyncio.run(fly_mission(control, Scripted()))
    assert control.onboard.drone.landed


def test_a_flight_that_breaks_does_not_leave_the_agent_waiting_for_ever():
    scene = blank_scene(gsd=0.05)
    control = MissionControl(Onboard(SimulatedDrone(scene, DroneSpec(battery_s=100)), Sharp(scene)), Intel("x"))
    control.onboard.step = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        asyncio.run(asyncio.wait_for(fly_mission(control, Scripted()), 10))


def test_people_can_send_reports_and_call_the_drone_back_in_flight():
    commander = Scripted()

    async def during(control, events):
        while control.onboard.drone.t < 30:
            await asyncio.sleep(0.005)
        control.add_report("You", "Check the barn")
        while control.onboard.drone.t < 60:
            await asyncio.sleep(0.005)
        control.onboard.go_home("called back by the team")

    control, events = fly(commander, rate=100, during=during)
    assert any("Check the barn" in new(message) for message in commander.asked)
    assert control.onboard.drone.t < 100 and control.onboard.homeward == "called back by the team"


def test_the_agent_never_sees_the_answers_or_reports_still_to_come():
    commander = Scripted(dict(look_up="secret tunnel farmer"), dict(people=[person()], targets=[target("old bridge")]))
    control, _ = fly(
        commander, people=((101.37, 21.93),), reports=[(0, "hello"), (10_000, "secret tunnel")], battery=120
    )
    text = " ".join(commander.asked)
    assert "Sighting S1" in text and 'Report 0, brief: "People are missing."' in text
    assert "secret" not in text.replace('For "secret tunnel farmer"', "")
    assert "101.3" not in text and "21.9" not in text
    assert all(set(record) <= {"t", "message", "answer", "refused", "applied_at"} for record in control.steps)


def test_a_stand_in_agent_can_be_given_the_delay_of_a_real_one():
    quick = fly(Scripted(), reports=[(40, "Look at the barn")], people=())[1]
    slow = fly(Scripted(), reports=[(40, "Look at the barn")], people=(), answer_s=20.0)[1]

    def applied(events):
        return next(t for kind, t, d in events if kind == "decision" and not d["on_ground"])

    assert applied(quick) < 45 and 60 <= applied(slow) < 65


def test_the_same_mission_twice_gives_the_same_result():
    runs = [fly(RuleCommander(), reports=[(0, "Smoke at the barn"), (50, "old bridge")]) for _ in range(2)]
    assert [d for _, d in photos(runs[0][1])] == [d for _, d in photos(runs[1][1])]


@pytest.mark.parametrize("commander", [None, RuleCommander()])
def test_with_or_without_an_agent_the_drone_finds_somebody_nobody_has_reported(commander):
    scene = blank_scene(gsd=0.05, persons=[Placed(30, 30, 1.7, 0.5)])
    control = MissionControl(Onboard(SimulatedDrone(scene), Sharp(scene)), Intel("People are missing."))
    asyncio.run(fly_mission(control, commander))
    assert len(control.onboard.reported()) == 1
