"""The mission as two MCP servers: the only way an agent can reach the drone or the ground team.

`lookout-drone` takes orders and says how the search is going. `lookout-intel`
holds field reports, named places and guidance. Photos never leave the drone:
the agent gets places, what covers them, scores and numbers. Every order goes through
the drone's own safety limits, and one it cannot accept comes back as an error
the agent can read. No tool reveals where the people really are.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from .intel import Intel
from .onboard import Onboard
from .sim import GuardrailError
from .strategies import Report

DRONE_INSTRUCTIONS = """One search-and-rescue drone that flies itself. Orders say where to look, not how to fly.
It takes wide photos from high up, which its high-altitude model turns into what covers the ground, and goes low to look
for people with its person detector. It keeps enough battery to get home and lands by itself. With no order it goes
wherever it expects the most finds per minute, so adding clues to its map is often enough."""
INTEL_INSTRUCTIONS = """What people on the ground know. Reports keep arriving during the flight. Some are vague, old or
wrong, and a later one can cancel an earlier one."""


class Option(BaseModel):
    """One place, what is known about it, and what searching it now would bring and cost."""

    name: str
    expected: float = Field(description="missing people expected there")
    searched: float = Field(description="how much of that chance has been used up by photos, 0 to 1")
    surveyed: bool = Field(description="whether the drone has photographed it from high up")
    cover: dict[str, float] = Field(description="what covers the ground, as shares, from the high-altitude model")
    photos: int = Field(description="photos a search would take")
    seconds: float = Field(description="seconds it would take, with the flight there")
    finds: float = Field(description="people it would be expected to find")
    per_minute: float = Field(description="finds per minute of battery: what going there now is worth")
    problem: str | None = Field(description="why it cannot be searched now")


class ClueInfo(BaseModel):
    report: int
    place: str
    likely: bool
    trust: str
    settled: bool = Field(description="someone has been found there")


class Sighting(BaseModel):
    id: int
    score: float = Field(description="how sure the detector is, 0 to 1")
    status: str = Field(description="open: not settled yet; confirmed; unsure; rejected")
    about: str = Field(description="where it is, on what, and the colour of the clothes")


class Situation(BaseModel):
    t: float = Field(description="seconds since take-off")
    where: str
    altitude_m: float
    doing: str
    search_s: float = Field(description="seconds left for searching, after keeping enough battery to get home")
    found: int = Field(description="people found so far")
    missing: int = Field(description="people still to be found, as far as anyone knows")
    options: list[Option] = Field(description="every place, the most worthwhile first")
    next_best: list[str] = Field(description="where the drone would go by itself, best first, with what it is worth")
    clues: list[ClueInfo] = Field(description="what reports have put on the map so far")
    sightings: list[Sighting]
    landed: bool


class News(BaseModel):
    events: list[str]
    reports: list[str]
    landed: bool


class PlaceInfo(BaseModel):
    name: str
    about: str


class Found(BaseModel):
    title: str
    text: str


class MissionControl:
    """One flight: the drone, what the ground team knows, and the mission clock.

    `rate` is how many times faster than real life the flight runs. While the
    agent is awake the clock never runs faster than real time, so a slow answer
    costs the drone exactly as many seconds as it would for real."""

    def __init__(self, onboard: Onboard, intel: Intel, rate: float = math.inf) -> None:
        self.onboard, self.intel, self.rate = onboard, intel, rate
        for place in intel.places:
            onboard.choose.add_place(place.name, (place.x0, place.y0, place.x1, place.y1))
        self.agent_awake = False
        self._waiting = False  # the agent is inside wait()
        self._unread = 0  # reports the agent has been told about
        self._changed = asyncio.Event()
        self._cleared = asyncio.Event()  # the agent has made its plan for take-off

    @property
    def reports(self) -> list[Report]:
        return self.onboard.reports()

    # ----------------------------------------------------------- time

    async def fly(self, agent: bool = False) -> None:
        """Run the whole flight, at the chosen speed. With an agent, the drone stays on the ground until the agent
        has read what is known so far and first waits for news: planning before take-off costs no battery."""
        drone, loop = self.onboard.drone, asyncio.get_running_loop()
        self.agent_awake = agent
        self._deliver()
        if agent:
            await self._cleared.wait()
        while not drone.landed:
            before, began = drone.t, loop.time()
            self.onboard.step()
            self._deliver()
            await self._pass(drone.t - before, loop.time() - began)
        self.agent_awake = False
        self._wake()

    async def _pass(self, seconds: float, spent: float = 0.0) -> None:
        """Let this much flight time go by. `spent` is how long working it out took, which counts towards it."""
        loop = asyncio.get_running_loop()
        if not math.isinf(self.rate):
            seconds -= spent * (min(self.rate, 1.0) if self.agent_awake else self.rate)
        while seconds > 1e-9:
            rate = min(self.rate, 1.0) if self.agent_awake else self.rate
            if math.isinf(rate):
                break
            started, changed = loop.time(), self._changed
            try:
                await asyncio.wait_for(changed.wait(), seconds / rate)
            except TimeoutError:
                pass
            seconds -= (loop.time() - started) * rate
        await asyncio.sleep(0)

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _deliver(self) -> None:
        for report in self.intel.deliver(self.onboard.drone.t):
            self.onboard.emit("report", id=report.id, source=report.source, text=report.text)
        if self._has_news() and not self.agent_awake:
            self.agent_awake = self._waiting  # from this moment the agent is thinking, and the clock knows
            self._wake()

    def release(self) -> None:
        """The agent is done or gone: the drone carries on alone and the clock stops waiting for it."""
        self.agent_awake = False
        self._cleared.set()
        self._wake()

    def set_rate(self, rate: float) -> None:
        self.rate = rate
        self._wake()

    # ----------------------------------------------------------- what the agent can ask

    def add_report(self, source: str, text: str) -> None:
        """Someone on the ground sends in a report during the flight."""
        report = self.intel.add(self.onboard.drone.t, source, text)
        self.onboard.emit("report", id=report.id, source=source, text=text)
        self._deliver()

    def _has_news(self) -> bool:
        return bool(self.onboard.news) or len(self.intel.reports) > self._unread or self.onboard.drone.landed

    async def wait(self, longest_s: float) -> News:
        drone = self.onboard.drone
        until = drone.t + longest_s
        if longest_s > 0:
            self._cleared.set()
        self._waiting, self.agent_awake = True, False
        self._wake()
        try:
            while not self._has_news() and drone.t < until:
                await asyncio.sleep(0) if math.isinf(self.rate) else await self._changed_or(0.05)
        finally:
            self._waiting, self.agent_awake = False, not drone.landed
            self._wake()
        events, self.onboard.news = self.onboard.news, []
        fresh, self._unread = self.intel.reports[self._unread:], len(self.intel.reports)
        return News(events=events, reports=[f"Report {r.id}, {r.source}, at {r.t:.0f} s: {r.text}" for r in fresh],
                    landed=drone.landed)

    async def _changed_or(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._changed.wait(), seconds)
        except TimeoutError:
            pass

    def situation(self) -> Situation:
        o, d = self.onboard, self.onboard.drone
        return Situation(
            t=d.t, where=o.where(d.x, d.y), altitude_m=d.altitude, doing=o.doing(), search_s=max(0.0, d.spare_battery()),
            found=o.map.found, missing=max(o.map.people - o.map.found, 0), options=self._options(), landed=d.landed,
            next_best=[f"{o.label(v.name)}: {v.finds:.3f} people in {v.seconds:.0f} s" for v in o.choose.ranked()[:3]],
            clues=[ClueInfo(report=c.report, place=c.place, likely=c.likely, trust=c.trust,
                            settled=(c.report, c.place) in o.map.settled) for c in o.map.clues],
            sightings=[Sighting(id=v.id, score=v.score, status=v.status, about=f"{o.describe(v)}. {v.note}")
                       for v in o.leads if v.status != "rejected"])

    def _options(self) -> list[Option]:
        """Every named place, ground beside one that a clue points at, and the parts of what it has seen from high up."""
        o, options = self.onboard, []
        for place, box in {**o.choose.places, **{c.place: c.box for c in o.map.clues}}.items():
            surveyed = o.choose.is_surveyed(box)
            for name, area in {place: box, **(o.choose.parts.get(place, {}) if surveyed else {})}.items():
                visit, known = o.choose.visit(name), o.map.summary(area)
                options.append(Option(
                    name=name, **known, surveyed=surveyed,
                    photos=len(visit.route) if visit else 0, seconds=visit.seconds if visit else 0,
                    finds=visit.finds if visit else 0, per_minute=visit.per_minute if visit else 0,
                    problem=None if visit else o.why_not(name)))
        return sorted(options, key=lambda v: -v.per_minute)


@contextmanager
def _explained() -> Iterator[None]:
    """Turn a refusal by the drone into an error the agent can read."""
    try:
        yield
    except GuardrailError as refusal:
        raise ToolError(str(refusal)) from refusal


def build_drone_server(control: MissionControl) -> MCPServer:
    server = MCPServer("lookout-drone", instructions=DRONE_INSTRUCTIONS, log_level="CRITICAL")
    onboard = control.onboard

    # async on purpose: they run one at a time on the event loop, and one drone cannot do two things at once

    @server.tool()
    async def situation() -> Situation:
        """What the drone is doing, the battery left, every sighting so far, and for every place what covers it, how
        many people to expect and what searching it now is worth."""
        return control.situation()

    @server.tool()
    async def add_clue(report: int, place: str, likely: bool, trust: Literal["low", "medium", "high"]) -> str:
        """Put on the map what a report says about a place: that a missing person is more likely there, or less. For
        ground right beside a place, put "north of", "east of", "south of" or "west of" before its name."""
        with _explained():
            onboard.add_clue(report, place, likely, trust)
        return f"report {report}: {place} {'more' if likely else 'less'} likely ({trust} trust)"

    @server.tool()
    async def drop_report(report: int) -> str:
        """Take everything a report put on the map off again: it was wrong, or the person it is about has been found."""
        gone = onboard.drop_report(report)
        return f"dropped report {report}" if gone else f"report {report} had nothing on the map"

    @server.tool()
    async def search(place: str) -> str:
        """Go to a place now and look for people from low down, dropping whatever the drone was doing."""
        with _explained():
            visit = onboard.search(place)
        return (f"searching {place}: {len(visit.route)} photos from {visit.altitude:.0f} m"
                + (", after a wide photo on arrival" if visit.wide_first else ""))

    @server.tool()
    async def survey(place: str) -> str:
        """Photograph a place from high up, so that the high-altitude model can say what covers it. The result comes
        as news. Use it before going down when it is not clear that a search is worth the battery."""
        with _explained():
            photos = onboard.survey(place)
        return f"on the way to {place} for {photos} wide photo{'s' if photos > 1 else ''}"

    @server.tool()
    async def return_home() -> str:
        """End the search early. The drone also does this by itself when the battery requires it."""
        onboard.go_home("called back by the agent")
        return "on the way home"

    @server.tool()
    async def wait_for_news(longest_s: float = 60.0) -> News:
        """Let the drone fly until something happens: a field report arrives, a wide photo has been read, a person is
        found, an order ends or the drone lands. Returns at the latest after `longest_s` of flying."""
        return await control.wait(longest_s)

    return server


def build_intel_server(intel: Intel) -> MCPServer:
    server = MCPServer("lookout-intel", instructions=INTEL_INSTRUCTIONS, log_level="CRITICAL")

    @server.tool()
    async def brief() -> str:
        """What the rescue team asked for before take-off."""
        return intel.brief

    @server.tool()
    async def list_places() -> list[PlaceInfo]:
        """The named places on the team's map and what they look like."""
        return [PlaceInfo(name=p.name, about=p.about) for p in intel.places]

    @server.tool()
    async def search_intel(query: str) -> list[Found]:
        """Search the guidance notes, every report so far and the named places. Returns the best few matches."""
        return [Found(title=h.title, text=h.text) for h in intel.search(query)]

    return server
