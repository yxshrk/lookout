"""One flight as the agent meets it: the drone in the air, the reports coming in, and the three things the agent can
do."""

from __future__ import annotations

import asyncio
import math

from pydantic import BaseModel, Field

from .. import events
from ..drone.news import EndedVisit, SeenPerson
from ..drone.onboard import Onboard
from ..geometry import inside
from ..search.answer import Answer
from ..search.places import side_of
from .clock import Clock
from .inbox import Inbox
from .intel import FieldReport, Intel
from .step import PlaceLine, Step, ground_in_words, message, parts_in_words, photographed_shares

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


class NotNow(Exception):
    """The agent asked for something it cannot have at this moment. The message says why."""


class MissionControl:
    """The drone, what the ground team knows, and the mission clock."""

    def __init__(self, onboard: Onboard, intel: Intel, rate: float = math.inf, answer_s: float | None = None) -> None:
        """`rate` is how many times faster than real life the flight runs. `answer_s` is for a stand-in agent that
        answers at once: its answers then take that many seconds of flight to arrive, as a real model's would."""
        self.onboard, self.intel, self.answer_s = onboard, intel, answer_s
        self.search = onboard.search
        for place in intel.places:
            self.search.places.add(place.name, (place.x0, place.y0, place.x1, place.y1))
        self.search.case.sources.add_report(0, "brief", intel.brief)
        onboard.sync()
        self.agent_awake = False
        self.clock = Clock(rate, lambda: self.agent_awake or onboard.judging)
        self.steps: list[dict] = []  # every step, for the record: what was read, answered and refused
        self._inbox = Inbox(onboard.unread)
        self._asked_at = 0.0  # flight time of the last step
        self._answers = 0  # how many the agent has given before take-off
        self._report_came = asyncio.Event()
        self._may_take_off = asyncio.Event()  # the agent has made its plan

    # ----------------------------------------------------------- the flight

    async def fly(self, agent: bool = False) -> None:
        """Run the whole flight, at the chosen speed. With an agent, the drone stays on the ground until the agent
        has made its plan, or its time for that is up: planning before take-off costs no battery."""
        drone, now = self.onboard.drone, asyncio.get_running_loop().time
        self.agent_awake = agent
        self.deliver()
        if agent:
            try:
                await asyncio.wait_for(self._may_take_off.wait(), GROUND_S)
            except TimeoutError:
                pass
        self._may_take_off.set()
        while not drone.landed:
            before, began = drone.t, now()
            self.onboard.step()
            self.deliver()
            await self.clock.let_pass(drone.t - before, now() - began)
        while self.onboard.judging:  # a verdict still counts after landing: the photos are still on the drone
            await self.clock.wait(0.05)
            self.onboard.collect()
            self.deliver()
        self._agent_thinks(False)

    async def _fly_until(self, t: float) -> None:
        drone = self.onboard.drone
        self._agent_thinks(False)
        while drone.t < t and not drone.landed:
            await self.clock.wait_a_little()
        self.agent_awake = not drone.landed

    def _agent_thinks(self, thinks: bool) -> None:
        self.agent_awake = thinks
        self.clock.wake()

    def release(self) -> None:
        """The agent is done or gone: the drone carries on alone and the clock stops waiting for it."""
        self._may_take_off.set()
        self._agent_thinks(False)

    # ----------------------------------------------------------- reports from the ground

    def deliver(self) -> None:
        """Hand over the reports that are due by now."""
        for report in self.intel.deliver(self.onboard.drone.t):
            self._take(report)
        if self._has_news():
            self.clock.wake()

    def add_report(self, source: str, text: str) -> int:
        """Someone on the ground sends in a report during the flight. Returns its number."""
        report = self.intel.add(self.onboard.drone.t, source, text)
        self._take(report)
        self.clock.wake()
        return report.id

    def _take(self, report: FieldReport) -> None:
        self.search.case.sources.add_report(report.id, report.source, report.text)
        self.onboard.emit(events.Report(report.id, report.source, report.text))
        self._inbox.add_report(report.id)
        self._report_came.set()
        self._report_came = asyncio.Event()

    async def next_report(self) -> None:
        """Returns when a report arrives, or at once if one is lying there that no news has told yet. A report is worth
        dropping a thought about anything else for."""
        if not self._inbox.has_new_reports():
            await self._report_came.wait()

    # ----------------------------------------------------------- the three tools

    async def wait(self, at: float | None = None) -> News:
        """Before take-off this returns at once, so the agent can see what its last answer changed. In the air it
        returns when something is worth a step: a report, the end of a visit to a target, a sighting that may
        well be one of the missing, or lines of the last answer that were refused. If the last step got no answer,
        the reports it held come back after a short pause. With `at` it returns at that moment of the flight at the
        latest, and whoever has nothing to do before then is done planning, so the drone may take off."""
        drone, case = self.onboard.drone, self.search.case
        if at is not None and at > drone.t:
            self._may_take_off.set()
        on_ground = not self._may_take_off.is_set()
        if not on_ground:
            await self._until_news(at)
        step = self._next_step(on_ground)
        self._asked_at = drone.t
        text = message(case, step)
        self.steps.append({"t": drone.t, "message": text})
        reports, sightings = case.sources.standing()
        return News(
            message=text,
            time=drone.t,
            places=[place.name for place in self.intel.places],
            reports=reports,
            sightings=sightings,
            visits=list(case.sources.visits),
            new_reports=step.new_reports,
            on_ground=on_ground,
            landed=drone.landed,
        )

    async def _until_news(self, at: float | None) -> None:
        drone, again = self.onboard.drone, math.inf
        if at is not None:
            again = at
        elif self._inbox.has_unanswered_reports():  # do not leave them lying
            again = drone.t + RETRY_S
        self._agent_thinks(False)
        try:
            while not self._has_news() and drone.t < again:
                await self.clock.wait_a_little()
        finally:
            self._agent_thinks(not drone.landed)

    def _has_news(self) -> bool:
        return self._inbox.has_news() or (self.onboard.drone.landed and not self.onboard.judging)

    async def update(self, answer: Answer, stand_in: bool = False) -> Applied:
        """Carry out an answer. One from a stand-in, given while the agent is away, does not make the news read: all of
        it comes again until the agent itself has answered. Nor is it asked to correct what was refused, or to say
        when the drone may take off."""
        if not self.steps:
            raise NotNow("there is nothing to answer yet: call wait_for_news first and read what it returns")
        on_ground, safe_calls = not self._may_take_off.is_set(), self.search.case.roster.safe_calls
        if self.answer_s and not on_ground:
            await self._fly_until(self._asked_at + self.answer_s)
        calls = len(safe_calls)
        refused = self.onboard.update(answer)
        for person, source, confirmed in safe_calls[calls:]:
            self.onboard.emit(events.SafeCall(person, source, confirmed))
        changed = bool(answer.retract or answer.people or answer.targets or answer.ground or answer.cleared)
        self.steps[-1] |= {"answer": answer.model_dump(), "refused": refused, "applied_at": self.onboard.drone.t}
        if not stand_in:
            self._inbox.answered(refused)
        if on_ground and not stand_in:
            self._answers += 1
            if not changed or self._answers >= GROUND_ANSWERS:
                self._may_take_off.set()  # it has made its plan
        self.clock.wake()
        return Applied(refused=refused, changed=changed)

    def search_notes(self, query: str) -> list[Found]:
        if self._may_take_off.is_set():
            raise NotNow("the notes can only be searched before take-off: in the air every second counts")
        return [Found(title=hit.title, text=hit.text) for hit in self.intel.search(query)]

    # ----------------------------------------------------------- what the agent reads

    def _next_step(self, on_ground: bool) -> Step:
        """Everything that is new, and how the search of the places it is about stands."""
        reports, items, refused = self._inbox.read()
        drone, places, now = self.onboard.drone, self.search.places, self._places()
        visits = [item for item in items if isinstance(item, EndedVisit)]
        visited = {visit.place for visit in visits}
        aimed = {(t.place, t.part) for t in self.search.case.targets if t.part and t.place in visited}
        searched = {line.name for line in now} | visited if drone.t > 0 else ()
        shown = self.search.map.photographed
        return Step(
            time=drone.t,
            left=max(0.0, drone.battery - drone.spec.reserve_s),
            places=now,
            new_reports=reports,
            visits=visits,
            sightings=[item for item in items if isinstance(item, SeenPerson)],
            refused=refused,
            on_ground=on_ground,
            photographed={place: photographed_shares(shown(places.box(place))) for place in visited},
            photographed_parts={
                (place, part): photographed_shares(shown(places.part_box(place, part))) for place, part in aimed
            },
            searched={place: self.search.map.summary(places.box(place))["searched"] for place in searched},
        )

    def _places(self) -> list[PlaceLine]:
        """Every place on the team's map and every strip of ground beside one that is in use, with what the
        high-altitude model made of it and whether that is from today."""
        about = {place.name: place.about for place in self.intel.places}
        used = (*self.search.case.targets, *self.search.case.cleared)
        lines = []
        for name in [*about, *sorted({line.place for line in used if side_of(line.place)})]:
            box = self.search.places.box(name)
            middle = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            today = [t for ground, t in self.onboard.wide_at if inside(ground, *middle)]
            ground = ground_in_words(self.search.map.summary(box)["cover"])
            lines.append(
                PlaceLine(
                    name,
                    about.get(name, ""),
                    ground,
                    f"wide photo, {today[-1]:.0f} s" if today else "satellite",
                    parts_in_words(self.search.places, name),
                )
            )
        return lines
