"""What the search knows, kept in step: the case file, the named places and the search map.

The agent changes the case file, and the drone's photos change the map. This turns the one into the other, and works
out for everybody the drone sees how likely they are to be one of the missing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..aircraft import Frame
from ..geometry import Box, Point, around, inside
from ..vision.sight import Sight
from .answer import OTHERS, Answer
from .belief import Group, SearchMap
from .casefile import Casefile
from .places import Places
from .roster import nobody_confirms

DARK = frozenset({"black", "grey"})  # trousers, hair and shade: on nearly everybody, so they say nothing
CLOTHES_FIT = 4.0  # how much likelier a sighting is to be somebody when the colours fit; as much less when they do not


@dataclass
class Sighting:
    """Somebody the detector saw and could not rule out. The rescue team hears of every one."""

    name: str  # S1, S2, ... as the agent knows it
    place: str  # the named place it is in, or nearest to
    wearing: str | None  # one or two main colours of the clothes
    photo_id: int  # the search photo it was first seen in
    photo: Box  # the ground that photo showed
    hit: float  # the detector's chance of spotting a person in that photo
    others: float  # people who are not the missing, and false alarms, to expect in one photo here
    likely: dict[str, float] = field(default_factory=dict)  # missing person -> the chance that this is them


class Search:
    def __init__(
        self,
        width_m: float,
        height_m: float,
        ground: np.ndarray | None,
        missing: float,
        sight: Sight,
        others_in: float,
        confirms: Callable[[int, str, int], bool] = nobody_confirms,
    ) -> None:
        """`ground` marks what belongs to the search area. `sight` is what the drone's models can see, and `others_in`
        how many photos it takes to see one person who is not missing, until a place shows otherwise. `confirms` is the
        ground team's word on a rescue (roster.py)."""
        self.places = Places(width_m, height_m)
        self.map = SearchMap(width_m, height_m, ground, people=missing, sight=sight)
        self.case = Casefile(round(missing), self.places.proper, self.places.parts_of, confirms)
        self.others_in = others_in
        self.sightings: list[Sighting] = []
        self.photos_at: list[Point] = []  # where the photos of the search were taken, not counting closer looks

    def update(self, answer: Answer) -> tuple[list[str], bool]:
        """Take in one answer of the agent. Returns what was refused, and whether anything has changed."""
        before = self.case.state()
        refused = self.case.apply(answer)
        changed = self.case.state() != before
        if changed:
            self.sync()
        return refused, changed

    def rescue(self, report: int, person: str, how_many: int) -> bool:
        """Take in a report that its sender has marked as a rescue. False if nobody of that name is missing."""
        if not self.case.roster.rescue(report, person, how_many):
            return False
        self.sync()
        return True

    def sync(self) -> None:
        """Bring the map in line with the people and targets on file."""
        case, groups = self.case, self._groups()
        cleared = tuple(self.places.box(c.place) for c in case.cleared)
        # Twice, and both are needed: how likely a sighting is to be somebody depends on where the map now expects them,
        # and the map then expects less of whoever has probably been seen.
        self.map.set_search(groups, cleared)
        wears = {p.name: p.wears for p in case.people}
        for sighting in self.sightings:  # a sighting can become likely later, when a report gives the clothes
            sighting.likely = {
                g.name: chance for g in groups if (chance := self._likely(sighting, g, wears.get(g.name, ()))) >= 0.005
            }
        counted = [s for s in self.sightings if s.name not in case.sources.taken_back]
        seen = {g.name: max((s.likely.get(g.name, 0) for s in counted), default=0.0) for g in groups}
        self.map.set_search([replace(g, seen=seen[g.name]) for g in groups], cleared)

    def _groups(self) -> list[Group]:
        """Everybody still missing, with the ground their targets stand for."""
        case, box = self.case, self.places.box
        missing = [(p.name, p.how_many) for p in case.people if p.status == "missing"]
        if case.others:
            missing.append((OTHERS, case.others))
        return [
            Group(
                name,
                how_many,
                targets=tuple(
                    (box(t.place), t.strength, self.places.part_box(t.place, t.part))
                    for t in case.targets
                    if t.person == name
                ),
                any_ground=tuple(box(g.place) for g in case.any_ground if g.person == name),
            )
            for name, how_many in missing
        ]

    def _likely(self, sighting: Sighting, group: Group, wears: tuple[str, ...]) -> float:
        """The chance that a sighting is this missing person: what the map expected of them in that photo, against
        what it expects of everybody else."""
        colours = set((sighting.wearing or "").split(" and ")) - {""}
        known = wears and colours and not colours <= DARK and not set(wears) <= DARK
        clothes = 1.0 if not known else CLOTHES_FIT if colours & set(wears) else 1 / CLOTHES_FIT
        them = group.how_many * self.map.share(group.name, sighting.photo) * sighting.hit * clothes
        return them / (them + sighting.others)

    def targets_at(self, x: float, y: float) -> list[str]:
        """The target places a point is in."""
        return sorted({t.place for t in self.case.targets if inside(self.places.box(t.place), x, y)})

    def photo_taken(self, x: float, y: float) -> None:
        """The drone has looked for people here, and not only gone closer to somebody it had seen."""
        self.photos_at.append((x, y))

    def end_visit(self, place: str) -> str:
        """Put a visit of the drone on file, so that the agent can point to it by the name this returns."""
        return self.case.sources.add_visit(place)

    def add_sighting(self, x: float, y: float, wearing: str | None, first: Frame) -> Sighting:
        """Somebody was seen, first in that photo. It is evidence for the search whoever it is: it is weighed against
        how many people who are not missing turn up in photos of this place."""
        place = self.places.nearest(x, y)
        here = self.places.named.get(place, (0.0, 0.0, 0.0, 0.0))
        before = sum(s.place == place and s.photo_id != first.index for s in self.sightings)
        photos = sum(inside(here, *spot) for spot in self.photos_at)
        sighting = Sighting(
            f"S{len(self.sightings) + 1}",
            place,
            wearing,
            first.index,
            around(first.x, first.y, first.width_m, first.height_m),
            self.map.sight.chance(first.gsd),
            (1 + before) / (self.others_in + photos),
        )
        self.sightings.append(sighting)
        self.case.sources.add_sighting(sighting.name)
        self.sync()
        return sighting
