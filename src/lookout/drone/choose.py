"""The maths that decides where the next minutes of battery are best spent.

Every place, part of a place and block of ground is a candidate. For each one
this works out a visit: which photos to take, from what height, how many
people to expect to spot, and how many seconds it takes to get there and do
it. The best visit is the one with the most finds per second, not the likeliest
place: a good chance far away can be worth less than a fair one next door.

    finds   = sum over the ground in the photos of
              (people expected there) x (chance of spotting one - chance already used up)
    seconds = climb + flight + descent + photos
    worth   = finds / seconds

This is the search theory rule that chance of success is the chance someone is
there times the chance of spotting them. Visits that would leave too little
battery to get home are cut short or left out, so whatever is chosen can be flown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..geometry import Box, Point, centre, inside, lawnmower
from ..search.belief import SearchMap
from ..search.places import Places
from .pilot import Pilot

WORTH_KEEPING = 0.25  # photos with less than this share of the visit's best photo are skipped
LOOK_CLOSELY_AT = 30  # candidates worked out exactly, after a quick estimate of all of them
LARGEST_TOO = 5  # and the ones with the most finds in all, whatever they are worth per second
MOST_PHOTOS = 12  # in one visit; a bigger place is searched one part at a time, so the drone stays free to react


@dataclass(frozen=True)
class Visit:
    name: str
    box: Box
    altitude: float
    route: tuple[Point, ...]
    finds: float  # people expected to be spotted
    seconds: float  # from where the drone is now until the last photo
    wide_first: bool = False  # start with a photo from high up


class Candidates(NamedTuple):
    """Everything there is to visit, at one altitude. The photo spots of all of them are in one long list."""

    names: list[str]
    spots: np.ndarray
    starts: np.ndarray  # where each candidate's spots begin in that list
    sizes: np.ndarray  # and how many there are
    centres: np.ndarray
    across: np.ndarray  # metres from one end of its spots to the other


class Chooser:
    def __init__(self, pilot: Pilot, search_map: SearchMap, places: Places) -> None:
        self.pilot, self.drone, self.map, self.places = pilot, pilot.drone, search_map, places
        self._surveyed: list[Box] = []  # ground shown by photos from high up
        self.blocks = self._blocks()  # the whole area cut into pieces, for ground that nobody has named
        self._spots: dict[tuple[Box, float], np.ndarray] = {}  # (box, altitude) -> where to take photos of it
        self._table: dict[float, Candidates] = {}  # every candidate at each altitude, laid out for a quick estimate
        self._table_of: dict[str, Box] = {}  # and the ones it was made for

    def _blocks(self) -> dict[str, Box]:
        area, altitudes, blocks = self.drone.area, self.pilot.altitudes, {}
        footprint = self.drone.camera.footprint(altitudes[len(altitudes) // 2])
        for scale in (1.3, 2.6):  # about 2 and about 8 photos
            columns, rows = (max(1, math.ceil(size / (step * scale))) for size, step in zip(area, footprint))
            for row in range(rows):
                for column in range(columns):
                    blocks[f"block {scale} {row} {column}"] = (
                        area[0] * column / columns,
                        area[1] * row / rows,
                        area[0] * (column + 1) / columns,
                        area[1] * (row + 1) / rows,
                    )
        return blocks

    def box(self, name: str) -> Box:
        """The ground a candidate covers: a block, or anything that search/places.py has a name for."""
        return self.blocks.get(name) or self.places.box(name)

    def label(self, name: str) -> str:
        """A candidate in words. Blocks have no name of their own, so say where they are."""
        if name not in self.blocks:
            return name
        x, y = centre(self.blocks[name])
        return " ".join(filter(None, (f"ground around ({x:.0f}, {y:.0f})", self.places.where(x, y))))

    def spots(self, box: Box, altitude: float) -> np.ndarray:
        """Where to take photos of a box from that height, row by row, leaving out no-fly zones."""
        if (box, altitude) not in self._spots:
            route = lawnmower(box[2] - box[0], box[3] - box[1], self.drone.camera.footprint(altitude), 0.1)
            spots = [(box[0] + x, box[1] + y) for x, y in route]
            self._spots[box, altitude] = np.array([p for p in spots if not self.drone.banned(*p)]).reshape(-1, 2)
        return self._spots[box, altitude]

    # ----------------------------------------------------------- visits

    def ranked(self) -> list[Visit]:
        """The most worthwhile visits on the whole map, best first."""
        guesses = self._estimates()
        visits = []
        for _, name, altitude, _ in sorted(guesses, reverse=True):
            if visit := self._exact(name, altitude):
                visits.append(visit)
                if len(visits) == LOOK_CLOSELY_AT:
                    break
        worked_out = {(v.name, v.altitude) for v in visits}
        for _, name, altitude, _ in sorted(guesses, key=lambda g: -g[3])[:LARGEST_TOO]:  # the largest, however far
            if (name, altitude) not in worked_out and (visit := self._exact(name, altitude)):
                visits.append(visit)
        return sorted(visits, key=lambda v: -v.finds / v.seconds)

    def _estimates(self) -> list[tuple[float, str, float, float]]:
        """(finds per second, name, altitude, finds) of every candidate the drone may be able to reach, worked out
        roughly and all at once."""
        self._lay_out()
        d, pilot, guesses = self.drone, self.pilot, []
        for altitude, table in self._table.items():
            wide, high = d.camera.footprint(altitude)
            gains = self.map.gains(table.spots, wide, high, self.map.sight.chance(d.camera.gsd(altitude)))
            kept = gains >= WORTH_KEEPING * np.repeat(np.maximum.reduceat(gains, table.starts), table.sizes)
            finds = np.add.reduceat(gains * kept, table.starts)
            photos = np.add.reduceat(kept.astype(int), table.starts)
            away = np.hypot(table.centres[:, 0] - d.x, table.centres[:, 1] - d.y)
            far = pilot.rules.cruise_over_m
            climbs = np.where(
                away > far, pilot.move_s(far + 1, d.altitude, altitude), pilot.move_s(0, d.altitude, altitude)
            )
            seconds = climbs + away / d.spec.speed_mps + photos * (d.spec.capture_s + high / d.spec.speed_mps)
            from_home = np.hypot(table.centres[:, 0] - d.home[0], table.centres[:, 1] - d.home[1])
            there_and_home = away + from_home - 2 * table.across
            reachable = (finds > 1e-6) & (there_and_home / d.spec.speed_mps <= pilot.budget())  # at the very best
            guesses += [(finds[i] / seconds[i], table.names[i], altitude, finds[i]) for i in np.flatnonzero(reachable)]
        return guesses

    def _lay_out(self) -> None:
        """Make the table afresh if a place has been added since the last time."""
        candidates = {**self.blocks, **self.places.boxes}
        if candidates == self._table_of:
            return
        self._table_of = candidates
        for altitude in self.pilot.altitudes:
            names = [n for n, box in candidates.items() if len(self.spots(box, altitude)) and not self._too_big(box)]
            spots = [self.spots(candidates[n], altitude) for n in names]
            sizes = np.array([len(s) for s in spots])
            self._table[altitude] = Candidates(
                names,
                np.concatenate(spots),
                np.cumsum(sizes) - sizes,
                sizes,
                centres=np.array([s.mean(0) for s in spots]),
                across=np.array([np.ptp(s, 0).max() for s in spots]),
            )

    def best(self) -> tuple[Visit | None, list[Visit]]:
        """The visit to make now, and the rest of the ranking.

        Most finds per second is the rule. Followed blindly it has one flaw: many small visits close by can each
        beat one large visit far away, until the battery no longer reaches the large one. So before a visit is
        chosen, the one with the most finds in all gets a last chance: if it can be made now but could not be
        made after the chosen visit, the drone goes there first."""
        ranked = self.ranked()
        if not ranked:
            return None, []
        first, d, budget = ranked[0], self.drone, self.pilot.budget()
        largest = max(ranked, key=lambda v: v.finds)
        still_fits = first.seconds + largest.seconds + d.return_cost(*largest.route[-1], largest.altitude) <= budget
        chosen = first if still_fits or largest.finds <= first.finds else largest
        return chosen, [v for v in ranked if v is not chosen]

    def _too_big(self, box: Box) -> bool:
        return len(self.spots(box, self.pilot.altitudes[-1])) > MOST_PHOTOS

    def _exact(self, name: str, altitude: float) -> Visit | None:
        d, move_s, box = self.drone, self.pilot.move_s, self.box(name)
        spots = self.spots(box, altitude)
        size, chance = d.camera.footprint(altitude), self.map.sight.chance(d.camera.gsd(altitude))
        if not len(spots):
            return None
        gains = self.map.gains(spots, *size, chance)
        if gains.max() <= 1e-6:
            return None
        route = [
            self._shifted((float(x), float(y)), size)
            for (x, y), gain in zip(spots, gains)
            if gain >= WORTH_KEEPING * gains.max()
        ]
        here = d.x, d.y
        if math.dist(route[-1], here) < math.dist(route[0], here):
            route.reverse()
        away, budget = d.distance(here, route[0]), self.pilot.budget()
        wide_first = self.wants_wide_photo(box, away)
        seconds = move_s(away, d.altitude, altitude) + d.spec.capture_s * (1 + wide_first)
        taken = 1
        if seconds + d.return_cost(*route[0], altitude) > budget:
            return None
        for before, spot in zip(route, route[1:]):  # as many as the battery allows
            more = seconds + move_s(d.distance(before, spot), altitude, altitude) + d.spec.capture_s
            if more + d.return_cost(*spot, altitude) > budget:
                break
            seconds, taken = more, taken + 1
        route = route[:taken]
        return Visit(name, box, altitude, tuple(route), self.map.added(route, *size, chance), seconds, wide_first)

    def _shifted(self, spot: Point, size: tuple[float, float]) -> Point:
        """A second photo of the same ground is taken from a little to the side. The same picture twice would show
        the detector nothing new, and the measured gain of a second look is for a shifted one."""
        again = self.map.looks_at(*spot) % 3
        x = min(max(spot[0] + again * size[0] / 3, 0), self.map.width_m)
        y = min(max(spot[1] + again * size[1] / 3, 0), self.map.height_m)
        return spot if not again or self.drone.banned(x, y) else (x, y)

    # ----------------------------------------------------------- the view from high up

    def wants_wide_photo(self, box: Box, away: float) -> bool:
        """The drone flies long hops high anyway, so one wide photo on arrival costs only the photo."""
        return self.pilot.wide_m is not None and away > self.pilot.rules.cruise_over_m and not self.is_surveyed(box)

    def surveyed_from_high(self, box: Box) -> None:
        """A wide photo has shown this ground."""
        self._surveyed.append(box)

    def is_surveyed(self, box: Box) -> bool:
        return any(inside(shown, *centre(box)) for shown in self._surveyed)
