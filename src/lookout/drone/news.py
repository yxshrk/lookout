"""What the drone tells people: the agent hears of the end of a visit to a target and of everybody who is seen, and the
rescue team of everybody it should go and look at."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EndedVisit:
    """A visit to a target that has ended."""

    name: str  # V1, V2, ...
    place: str
    photos: int
    sightings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeenPerson:
    name: str  # S1, S2, ...
    words: str  # "one person, yellow clothes, white building"
    likely: dict[str, float] = field(default_factory=dict)  # person -> chance that it is them


@dataclass
class ReportedPerson:
    """Somebody the rescue team is told about."""

    x: float  # metres
    y: float
    score: float
    t: float  # mission time of the first sighting
    frame: int
    hits: int = 1  # how many detections were merged into it


@dataclass
class Stay:
    """The photos taken in one target place before the drone moves on."""

    place: str
    photos: int = 0
    sightings: list[str] = field(default_factory=list)
    leaving: bool = False  # the drone has moved on; the agent hears of it once every verdict on these photos is in


class Unread:
    """The news the agent has not read yet, and the visits that will become news once they end."""

    def __init__(self) -> None:
        self.items: list[EndedVisit | SeenPerson] = []
        self.wake = False  # something in it is worth a step of the agent
        self._stays: dict[str, Stay] = {}  # target places the drone is taking photos in

    def person_seen(self, person: SeenPerson, worth_a_step: bool) -> None:
        self.items.append(person)
        self.wake |= worth_a_step

    def visit_ended(self, visit: EndedVisit) -> None:
        self.items.append(visit)
        self.wake = True

    def take(self) -> list[EndedVisit | SeenPerson]:
        """All of it, which the agent then knows."""
        items, self.items, self.wake = self.items, [], False
        return items

    def photo_in(self, places: Iterable[str]) -> None:
        for place in places:
            stay = self._stays.setdefault(place, Stay(place))
            stay.photos, stay.leaving = stay.photos + 1, False

    def seen_in(self, places: Iterable[str], sighting: str) -> None:
        for place in places:
            self._stays.setdefault(place, Stay(place)).sightings.append(sighting)

    def leave(self, gone_from: Callable[[str], bool]) -> None:
        """The drone moves on, away from some of the places."""
        for place, stay in self._stays.items():
            if gone_from(place):
                stay.leaving = True

    def ended(self, waiting: Callable[[str], bool]) -> list[Stay]:
        """The stays that are over, each given once. One whose photos still wait for a verdict comes later."""
        over = [stay for place, stay in self._stays.items() if stay.leaving and not waiting(place)]
        for stay in over:
            del self._stays[stay.place]
        return over
