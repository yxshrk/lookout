"""The mission as one MCP server: the only way an agent reaches the search.

It has three tools, and none of them flies the drone:

    wait_for_news   lets the drone fly until something is worth a thought, and returns it in words
    update_search   takes the agent's answer: who is missing, where they might be, what was wrong
    search_notes    asks the rescue team's notes a question, before take-off only

Photos never leave the drone. The agent gets places, what covers them, and
who was seen, as text. Every answer is checked, and a line that cannot be
used comes back with the reason. No tool reveals where the people really are.
"""

from __future__ import annotations

import asyncio
import math

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ..drone.choose import side_of
from ..drone.onboard import Onboard
from ..drone.strategies import Report
from . import step
from .casefile import Answer, Cleared, GroundReading, PersonChange, Target
from .intel import FieldReport, Intel

INSTRUCTIONS = """The search for missing people with one drone that flies itself. You cannot steer it. It goes wherever a
find is most likely for each second of battery, given who is missing and where reports put them, and it always gets
home. Your part is to keep that up to date: call wait_for_news, read what it returns, answer with update_search, and
repeat until the drone has landed."""
GROUND_S = 60.0  # the longest the agent may plan before the drone takes off, also while an answer is still awaited
GROUND_ANSWERS = 4  # and the most answers it may give in that time
RETRY_S = 15.0  # how long after a step with no answer its unread reports are tried again


class News(BaseModel):
    """One step: what is new and how the search stands, and what an answer may name."""

    message: str = Field(description="everything there is to read for this step")
    time: float = Field(description="seconds since take-off")
    places: list[str] = Field(description="the places an answer may name; the ground beside one counts too")
    reports: list[str] = Field(description="the reports an answer may give as its source")
    sightings: list[str] = Field(description="the sightings an answer may give as its source")
    visits: list[str] = Field(description="the visits a ground reading may give as its source")
    new_reports: list[int]
    on_ground: bool = Field(description="the drone has not taken off yet")
    landed: bool


class Applied(BaseModel):
    refused: list[str] = Field(description="lines that could not be used, each with the reason")
    changed: bool


class Found(BaseModel):
    title: str
    text: str


def parts_in_words(onboard: Onboard, place: str) -> str:
    """The parts of a place as the agent reads them, grouped by size: "west, middle and east, each 167 x 70 m", or
    "north and south sides, each 420 x 148 m; ...; north-west, north-east, south-west and south-east corners and the
    middle, each 140 x 148 m"."""
    sizes: dict[str, list[str]] = {}
    for word in onboard.parts_of(place):
        x0, y0, x1, y1 = onboard.part_box(place, word)
        sizes.setdefault(f"{x1 - x0:.0f} x {y1 - y0:.0f} m", []).append(word)
    if len(sizes) == 1:  # a long place, cut one way only
        [(size, words)] = sizes.items()
        return f"{', '.join(words[:-1])} and {words[-1]}, each {size}" if len(words) > 1 else ""
    groups = []
    for size, words in sizes.items():
        sides = [w for w in words if w in ("north", "south", "east", "west")]
        cells = [w for w in words if w not in sides]
        named = (f"{' and '.join(sides)} side{'s' if len(sides) > 1 else ''}" if sides else "") + \
                (" and " if sides and cells else "") + \
                (", ".join([c for c in cells if c != "middle"]) + (" corners" if any(c != "middle" for c in cells) else "")
                 + (" and the middle" if "middle" in cells else "") if cells else "")
        groups.append(f"{named.strip(', ')}, each {size}" if len(words) > 1 else f"{named}, {size}")
    return "; ".join(groups)


class MissionControl:
    """One flight: the drone, what the ground team knows, and the mission clock.

    `rate` is how many times faster than real life the flight runs. While the
    agent is thinking, or a verdict of the judge is out, the clock never runs
    faster than real time, so a slow answer costs the drone exactly as many
    seconds as it would for real.
    `answer_s` is for a stand-in agent that answers at once: its answers then
    take that many seconds of flight to arrive, as a real model's would."""

    def __init__(self, onboard: Onboard, intel: Intel, rate: float = math.inf, answer_s: float | None = None) -> None:
        self.onboard, self.intel, self.rate, self.answer_s = onboard, intel, rate, answer_s
        for place in intel.places:
            onboard.choose.add_place(place.name, (place.x0, place.y0, place.x1, place.y1))
        onboard.case.add_report(0, "brief", intel.brief)
        onboard.sync()
        self.agent_awake = False
        self._owed = 0.0  # flight seconds the real clock is ahead by, to be taken off the next waits
        self.steps: list[dict] = []  # every step, for the record: what was read, answered and refused
        self._new: list[int] = [0]  # reports the agent has not read yet
        self._refused: list[str] = []  # what code could not use from the last answer
        self._correct = False  # those refusals are worth a step of their own
        self._corrected = False  # the answer before had refusals too
        self._unanswered: tuple[list[int], list] | None = None  # the news of a step that got no answer
        self._asked_at = 0.0
        self._answers = 0
        self._changed = asyncio.Event()
        self._report = asyncio.Event()
        self._cleared = asyncio.Event()  # the agent has made its plan for take-off

    @property
    def reports(self) -> list[Report]:
        return self.onboard.reports()

    # ----------------------------------------------------------- time

    async def fly(self, agent: bool = False) -> None:
        """Run the whole flight, at the chosen speed. With an agent, the drone stays on the ground until the agent
        has made its plan, or its time for that is up: planning before take-off costs no battery."""
        drone, loop = self.onboard.drone, asyncio.get_running_loop()
        self.agent_awake = agent
        self._deliver()
        if agent:
            try:
                await asyncio.wait_for(self._cleared.wait(), GROUND_S)
            except TimeoutError:
                pass
        self._cleared.set()
        while not drone.landed:
            before, began = drone.t, loop.time()
            self.onboard.step()
            self._deliver()
            await self._pass(drone.t - before, loop.time() - began)
        while self.onboard.judging:  # a verdict still counts after landing: the photos are still on the drone
            await self._changed_or(0.05)
            self.onboard.collect()
            self._deliver()
        self.agent_awake = False
        self._wake()

    async def _pass(self, seconds: float, spent: float = 0.0) -> None:
        """Let this much flight time go by. `spent` is how long working it out took, which counts towards it. A step
        that took longer than the flight time it covered is paid back by the next ones, so while a model thinks the
        drone's clock keeps up with the real one: its thinking costs the battery exactly what it would for real."""
        loop = asyncio.get_running_loop()
        rate = min(self.rate, 1.0) if self._slow() else self.rate
        if math.isinf(rate):
            self._owed = 0.0
        else:
            seconds -= spent * rate + self._owed
            self._owed = max(0.0, -seconds)
        while seconds > 1e-9:
            rate = min(self.rate, 1.0) if self._slow() else self.rate
            if math.isinf(rate):
                break
            started, changed = loop.time(), self._changed
            try:
                await asyncio.wait_for(changed.wait(), seconds / rate)
            except TimeoutError:
                pass
            seconds -= (loop.time() - started) * rate
        await asyncio.sleep(0)

    def _slow(self) -> bool:
        """Someone is working something out, so time passes as for real."""
        return self.agent_awake or self.onboard.judging

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _deliver(self) -> None:
        for report in self.intel.deliver(self.onboard.drone.t):
            self._take(report)
        if self._has_news():
            self._wake()

    def _take(self, report: FieldReport) -> None:
        self.onboard.case.add_report(report.id, report.source, report.text)
        self.onboard.emit("report", id=report.id, source=report.source, text=report.text)
        self._new.append(report.id)
        self._report.set()
        self._report = asyncio.Event()

    def release(self) -> None:
        """The agent is done or gone: the drone carries on alone and the clock stops waiting for it."""
        self.agent_awake = False
        self._cleared.set()
        self._wake()

    def set_rate(self, rate: float) -> None:
        self.rate = rate
        self._wake()

    def add_report(self, source: str, text: str) -> int:
        """Someone on the ground sends in a report during the flight. Returns its number."""
        report = self.intel.add(self.onboard.drone.t, source, text)
        self._take(report)
        self._wake()
        return report.id

    async def next_report(self) -> None:
        """Returns when a report arrives, or at once if one is lying there that no news has told yet. A report is worth
        dropping a thought about anything else for."""
        if not self._new:
            await self._report.wait()

    # ----------------------------------------------------------- the three tools

    def _has_news(self) -> bool:
        return bool(self._new) or self.onboard.wake or self._correct or (self.onboard.drone.landed and not self.onboard.judging)

    async def wait(self, at: float | None = None) -> News:
        """Before take-off this returns at once, so the agent can see what its last answer changed. In the air it
        returns when something is worth a step: a report, the end of a visit to a target, a sighting that may
        well be one of the missing, or lines of the last answer that were refused. If the last step got no answer,
        the reports it held come back after a short pause. With `at` it returns at that moment of the flight at the
        latest, and whoever has nothing to do before then is done planning, so the drone may take off."""
        onboard, drone = self.onboard, self.onboard.drone
        if at is not None and at > drone.t:
            self._cleared.set()
        on_ground = not self._cleared.is_set()
        if not on_ground:
            self.agent_awake = False
            self._wake()
            unread = self._unanswered and self._unanswered[0]  # reports of a step that got no answer: do not leave them lying
            again = at if at is not None else drone.t + RETRY_S if unread else math.inf
            try:
                while not self._has_news() and drone.t < again:
                    await asyncio.sleep(0) if math.isinf(self.rate) else await self._changed_or(0.05)
            finally:
                self.agent_awake = not drone.landed
                self._wake()
        reports, items = self._unanswered or ([], [])
        reports, items = sorted({*reports, *self._new}), [*items, *onboard.news]
        self._new, onboard.news, onboard.wake = [], [], False
        refused, self._refused, self._correct = self._refused, [], False
        self._unanswered, self._asked_at = (reports, items), drone.t
        case, places = onboard.case, self._places()
        visits = [item for item in items if isinstance(item, step.Visit)]
        named = {line.name for line in places} | {v.place for v in visits}
        now = step.Step(time=drone.t, left=max(0.0, drone.battery - drone.spec.reserve_s), places=places, new_reports=reports,
                        visits=visits, sightings=[item for item in items if isinstance(item, step.Sighting)],
                        refused=refused, on_ground=on_ground,
                        photographed={v.place: step.photographed_shares(onboard.map.photographed(onboard.choose.box(v.place)))
                                      for v in visits},
                        photographed_parts={(t.place, t.part): step.photographed_shares(onboard.map.photographed(
                                                onboard.part_box(t.place, t.part)))
                                            for t in case.targets if t.part and t.place in {v.place for v in visits}},
                        searched={name: onboard.map.summary(onboard.choose.box(name))["searched"] for name in named}
                        if drone.t > 0 else {})
        message = step.message(case, now)
        self.steps.append({"t": drone.t, "message": message})
        return News(message=message, time=drone.t, places=[p.name for p in self.intel.places],
                    reports=[str(n) for n, r in sorted(case.reports.items()) if not r.taken_back],
                    sightings=sorted(case.sightings - case.taken_back), visits=list(case.visits), new_reports=reports, on_ground=on_ground, landed=drone.landed)

    def _places(self) -> list[step.PlaceLine]:
        """Every place on the team's map and every strip of ground beside one that is in use, with what the
        high-altitude model made of it and whether that is from today."""
        onboard, about = self.onboard, {p.name: p.about for p in self.intel.places}
        beside = {x.place for x in (*onboard.case.targets, *onboard.case.cleared) if side_of(x.place)}
        lines = []
        for name in [*about, *sorted(beside)]:
            box = onboard.choose.box(name)
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            today = [t for (x0, y0, x1, y1), t in onboard.wide_at if x0 <= x <= x1 and y0 <= y <= y1]
            lines.append(step.PlaceLine(name, about.get(name, ""), step.ground_in_words(onboard.map.summary(box)["cover"]),
                                        f"wide photo, {today[-1]:.0f} s" if today else "satellite", parts_in_words(onboard, name)))
        return lines

    async def update(self, answer: Answer, stand_in: bool = False) -> Applied:
        """Carry out an answer. One from a stand-in, given while the agent is away, does not make the news read: all of
        it comes again until the agent itself has answered. Nor is it asked to correct what was refused, or to say
        when the drone may take off."""
        onboard, drone = self.onboard, self.onboard.drone
        on_ground = not self._cleared.is_set()
        if self.answer_s and not on_ground:
            await self._fly_until(self._asked_at + self.answer_s)
        calls = len(onboard.case.safe_calls)
        refused = onboard.update(answer)
        for person, source, confirmed in onboard.case.safe_calls[calls:]:
            onboard.emit("safe_call", person=person, source=source, confirmed=confirmed)
        changed = bool(answer.retract or answer.people or answer.targets or answer.ground or answer.cleared)
        if not stand_in:
            self._correct = bool(refused) and not self._corrected  # one step to correct them, not a loop
            self._refused, self._corrected, self._unanswered = refused, bool(refused), None
        self.steps[-1] |= {"answer": answer.model_dump(), "refused": refused, "applied_at": drone.t}
        if on_ground and not stand_in:
            self._answers += 1
            if not changed or self._answers >= GROUND_ANSWERS:
                self._cleared.set()  # it has made its plan
        self._wake()
        return Applied(refused=refused, changed=changed)

    async def _fly_until(self, t: float) -> None:
        drone = self.onboard.drone
        self.agent_awake = False
        self._wake()
        while drone.t < t and not drone.landed:
            await asyncio.sleep(0) if math.isinf(self.rate) else await self._changed_or(0.05)
        self.agent_awake = not drone.landed

    def search_notes(self, query: str) -> list[Found]:
        if self._cleared.is_set():
            raise ToolError("the notes can only be searched before take-off: in the air every second counts")
        return [Found(title=hit.title, text=hit.text) for hit in self.intel.search(query)]

    async def _changed_or(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._changed.wait(), seconds)
        except TimeoutError:
            pass


def build_server(control: MissionControl) -> MCPServer:
    server = MCPServer("lookout", instructions=INSTRUCTIONS, log_level="CRITICAL")

    # async on purpose: they run one at a time on the event loop, and one search has one state

    @server.tool()
    async def wait_for_news(at: float | None = None) -> News:
        """Let the drone fly until something is worth a thought: a new report, the end of a visit to one of your
        targets (also when nobody was seen), a sighting that may be one of the missing, or lines of your last
        answer that were refused. Reports that got no answer come back too, after a short pause. With `at`, a moment
        of the flight in seconds, it returns then at the latest, and a drone still on the ground takes off. Returns
        the news and the state of the search as one message to read."""
        return await control.wait(at)

    @server.tool()
    async def update_search(thought: str, retract: list[str], people: list[PersonChange], targets: list[Target],
                            ground: list[GroundReading], cleared: list[Cleared], stand_in: bool = False) -> Applied:
        """Change who is being looked for, where, and whether the reading of the ground there can be trusted. Every
        list holds changes only and may be empty. Each line names the report, sighting or visit it rests on.
        `stand_in`: somebody else answers while you are away, so the news stays unread for you. Returns the lines
        that were refused, with the reason."""
        return await control.update(Answer(thought=thought, retract=retract, people=people, targets=targets, ground=ground,
                                           cleared=cleared), stand_in)

    @server.tool()
    async def search_notes(query: str) -> list[Found]:
        """Before take-off only: search the rescue team's notes, such as how lost people behave. Returns the best
        few matches."""
        return control.search_notes(query)

    return server
