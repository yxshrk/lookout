"""Everything that can happen in a flight: one class for each kind of event, with its fields.

The drone, the agent and the mission's clock say what happens by sending one of these. The flight keeps them in order
and adds the time, and the page, the replay and the scoring read nothing else. An event or a field that is not written
down here can't be sent. tests/test_events.py checks the types over whole flights, and that the page asks for nothing
that doesn't exist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Literal, TypedDict

from .geometry import Box, Point

KINDS: dict[str, type[Event]] = {}  # every class below by the name it is recorded and read under


@dataclass
class Event:
    kind: ClassVar[str]

    def __init_subclass__(cls, kind: str) -> None:
        cls.kind = kind
        KINDS[kind] = cls

    def data(self) -> dict[str, Any]:
        """The fields by name, without those that are None."""
        found = {field.name: getattr(self, field.name) for field in fields(self)}
        return {name: value for name, value in found.items() if value is not None}


Emit = Callable[[Event], None]


def silent(event: Event) -> None:
    """For when nobody listens."""


# ----------------------------------------------------------- the flight as a whole


class CodeVersion(TypedDict):
    commit: str
    changed: bool  # tracked files differed from that commit
    code: str  # a fingerprint of the code and models.toml


class PlaceOnMap(TypedDict):
    name: str
    box: Box


class PersonFound(TypedDict):
    """One missing person, shown once the flight is over."""

    x: float
    y: float
    found: bool
    at: float | None  # when, in seconds
    photographed: bool
    nearest_m: float | None  # to the nearest report; None if the drone reported nobody
    mentioned: bool  # a report or the brief says where they really are


@dataclass
class Start(Event, kind="start"):
    code: CodeVersion
    title: str
    brief: str
    area: Point  # width and height of the map
    home: Point
    battery: float
    reserve: float
    models: dict[str, str]  # role -> label
    no_fly: tuple[Box, ...]
    satellite: str | None  # the date of the satellite picture, if there is one
    credit: str
    places: list[PlaceOnMap]


@dataclass
class Expect(Event, kind="expect"):
    """Where the drone now expects people, for the page to draw."""

    columns: int
    rows: str  # one byte a cell, 0 to 255, row by row, in base64


@dataclass
class Crashed(Event, kind="crashed"):
    """The flight itself broke off."""

    why: str


@dataclass
class Debrief(Event, kind="debrief"):
    found: int
    total: int
    false_alarms: int
    bystanders: int  # real people who are in the map but not missing
    wrong: list[int]  # the leads that were false alarms
    photos: int
    distance: float
    people: list[PersonFound]
    reports: int
    safe_calls: list[tuple[str, str, bool]]  # person, source, confirmed by the ground team
    answered_by: dict[str, list[str]]  # role -> the model that really gave each answer


# ----------------------------------------------------------- the drone


class SpotInPhoto(TypedDict):
    px: float
    py: float
    size: float
    score: float


class OtherVisit(TypedDict):
    name: str
    finds: float
    seconds: float


@dataclass
class Pose(Event, kind="pose"):
    x: float
    y: float
    altitude: float
    battery: float
    to_get_home: float
    why: Literal["own", "wide", "check", "home"]  # searching, high up, a closer look, on the way home


@dataclass
class Task(Event, kind="task"):
    """The drone has chosen its next visit."""

    name: str
    box: Box
    altitude: float
    photos: int
    finds: float  # people expected to be spotted
    seconds: float
    others: list[OtherVisit]  # the next best


@dataclass
class TaskDone(Event, kind="task_done"):
    name: str
    how: str
    taken: int
    photos: int


@dataclass
class Photo(Event, kind="photo"):
    id: int
    x: float
    y: float
    w: float
    h: float
    altitude: float
    why: Literal["own", "wide", "check"]
    sightings: list[SpotInPhoto]
    chance: float  # of spotting a person in it, next to one from the lowest search altitude
    cover: dict[str, float] | None = None  # from high up only: kind of ground -> share


@dataclass
class Lead(Event, kind="lead"):
    """Something that may be a person, or what has become of it."""

    id: int
    x: float
    y: float
    score: float
    status: Literal["open", "confirmed", "unsure", "rejected"]
    note: str
    photo: int
    wearing: str | None
    where: str


@dataclass
class Sighting(Event, kind="sighting"):
    """A person was seen, or could not be ruled out."""

    name: str
    lead: int
    place: str
    likely: dict[str, float]  # missing person -> the chance that it is them


@dataclass
class JudgeAsked(Event, kind="judge_asked"):
    photo: int
    spots: int
    dropped: int  # doubtful spots that did not fit on the sheet


@dataclass
class Judged(Event, kind="judged"):
    """The second look has answered, or failed."""

    photo: int
    answers: list[str] | None = None
    failed: str | None = None


@dataclass
class Visit(Event, kind="visit"):
    """The drone has left a target place."""

    name: str
    place: str
    photos: int
    sightings: list[str]
    searched: float


@dataclass
class Homeward(Event, kind="homeward"):
    reason: str


@dataclass
class Landed(Event, kind="landed"):
    reason: str | None


# ----------------------------------------------------------- the reports and who reads them


class SearchTarget(TypedDict, total=False):
    person: str
    place: str
    strength: str
    box: Box
    part: str  # this and its box only if the target names a part
    part_box: Box


class MissingGroup(TypedDict):
    person: str
    how_many: int


@dataclass
class Report(Event, kind="report"):
    id: int
    source: str
    text: str


@dataclass
class Rescue(Event, kind="rescue"):
    """Somebody on the ground marked a report on the page as a rescue."""

    person: str
    how_many: int
    source: str
    search: list[SearchTarget]
    missing: list[MissingGroup]


@dataclass
class Thinking(Event, kind="thinking"):
    pass


@dataclass
class LookedUp(Event, kind="looked_up"):
    query: str
    titles: list[str]


@dataclass
class Decision(Event, kind="decision"):
    """One answer of the agent, line by line as in search/answer.py, and what became of it."""

    thought: str
    retract: list[str]
    people: list[dict]
    targets: list[dict]
    ground: list[dict]
    cleared: list[dict]
    refused: list[str]
    seconds: float
    on_ground: bool
    search: list[SearchTarget] | None = None  # the flight adds these two: what the search rests on from here
    missing: list[MissingGroup] | None = None


@dataclass
class SafeCall(Event, kind="safe_call"):
    """The agent called somebody safe."""

    person: str
    source: str
    confirmed: bool


@dataclass
class Dropped(Event, kind="dropped"):
    """A thought was given up for newer news."""

    why: str


@dataclass
class NoAnswer(Event, kind="no_answer"):
    why: str


@dataclass
class HandedOver(Event, kind="handed_over"):
    to: str


@dataclass
class HandedBack(Event, kind="handed_back"):
    to: str


@dataclass
class AgentLost(Event, kind="agent_lost"):
    """The agent's own loop broke. The drone carries on alone."""

    why: str
