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

import numpy as np

from .belief import SearchMap
from .sim import Box, Drone, Point
from .strategies import lawnmower

WORTH_KEEPING = 0.25  # photos with less than this share of the visit's best photo are skipped
LOOK_CLOSELY_AT = 30  # candidates worked out exactly, after a quick estimate of all of them
LARGEST_TOO = 5  # and the ones with the most finds in all, whatever they are worth per second
SIDES = {"north of": (0, -1), "east of": (1, 0), "south of": (0, 1), "west of": (-1, 0)}
NEXT_TO = (60.0, 120.0)  # metres; how far "north of" a place reaches: as far as the place is deep, within these
MOST_PHOTOS = 12  # in one visit; a bigger place is searched one part at a time, so the drone stays free to react
COMPASS = (("north-west", "north", "north-east"), ("west", "middle", "east"), ("south-west", "south", "south-east"))


@dataclass(frozen=True)
class Visit:
    name: str
    box: Box
    altitude: float
    route: tuple[Point, ...]
    finds: float  # people expected to be spotted
    seconds: float  # from where the drone is now until the last photo
    wide_first: bool = False  # start with a photo from high up

    @property
    def per_minute(self) -> float:
        return 60 * self.finds / self.seconds


def side_of(name: str) -> str | None:
    """"north of" for the ground north of a place, None for a place itself."""
    return next((side for side in SIDES if name.startswith(f"{side} ")), None)


class Chooser:
    def __init__(self, drone: Drone, search_map: SearchMap, altitudes: list[float], wide_m: float | None,
                 cruise_over_m: float, spare_s: float) -> None:
        """`wide_m` is the height for long hops and wide photos; None if the drone has no high-altitude model."""
        self.drone, self.map, self.altitudes, self.wide_m = drone, search_map, altitudes, wide_m
        self.cruise_over_m, self.spare_s = cruise_over_m, spare_s
        self.places: dict[str, Box] = {}
        self.parts: dict[str, dict[str, Box]] = {}  # place name -> its parts
        self.surveyed: list[Box] = []  # ground covered by photos from high up
        self._boxes: dict[str, Box] = {}
        self._spots: dict[str, dict[float, np.ndarray]] = {}
        self._table: dict[float, tuple] | None = None
        area = drone.scene.width_m, drone.scene.height_m
        w, h = drone.camera.footprint(altitudes[len(altitudes) // 2])
        for scale in (1.3, 2.6):  # about 2 and about 8 photos
            columns, rows = (max(1, math.ceil(size / (step * scale))) for size, step in zip(area, (w, h)))
            for row in range(rows):
                for column in range(columns):
                    self._add(f"block {scale} {row} {column}", (
                        area[0] * column / columns, area[1] * row / rows,
                        area[0] * (column + 1) / columns, area[1] * (row + 1) / rows))

    def add_place(self, name: str, box: Box) -> None:
        self.places[name] = box
        self._add_with_parts(name, box)

    def _add_with_parts(self, name: str, box: Box) -> None:
        self._add(name, box)
        x0, y0, x1, y1 = box
        columns, rows = min(3, max(1, round((x1 - x0) / 75))), min(3, max(1, round((y1 - y0) / 60)))
        self.parts[name] = {}
        if columns * rows > 1:
            across, down = ({1: (1,), 2: (0, 2), 3: (0, 1, 2)}[n] for n in (columns, rows))
            for j, row in enumerate(down):
                for i, column in enumerate(across):
                    part = f"{name}, {COMPASS[row][column]}"
                    self.parts[name][part] = (x0 + (x1 - x0) * i / columns, y0 + (y1 - y0) * j / rows,
                                              x0 + (x1 - x0) * (i + 1) / columns, y0 + (y1 - y0) * (j + 1) / rows)
                    self._add(part, self.parts[name][part])

    def _add(self, name: str, box: Box) -> None:
        self._boxes[name], self._spots[name], self._table = box, {}, None
        for altitude in self.altitudes:
            route = lawnmower(box[2] - box[0], box[3] - box[1], self.drone.camera.footprint(altitude), 0.1)
            spots = [(box[0] + x, box[1] + y) for x, y in route]
            self._spots[name][altitude] = np.array([p for p in spots if not self.drone.banned(*p)]).reshape(-1, 2)

    def box(self, name: str) -> Box | None:
        """The ground a name stands for: a place, a part of one, or the strip beside one, such as "north of barn"."""
        if name not in self._boxes and (beside := self._beside(name)):
            self._add_with_parts(name, beside)
        return self._boxes.get(name)

    def _beside(self, name: str) -> Box | None:
        side = side_of(name)
        around = self._boxes.get(name[len(side) + 1:]) if side and not side_of(name[len(side) + 1:]) else None
        if around is None:
            return None
        (x0, y0, x1, y1), (right, down) = around, SIDES[side]
        deep = min(max(x1 - x0 if right else y1 - y0, NEXT_TO[0]), NEXT_TO[1])
        wider = max(NEXT_TO[0] - (y1 - y0 if right else x1 - x0), 0) / 2  # beside a small thing is more than its own width
        if right:
            x0, x1, y0, y1 = *((x1, x1 + deep) if right > 0 else (x0 - deep, x0)), y0 - wider, y1 + wider
        else:
            y0, y1, x0, x1 = *((y1, y1 + deep) if down > 0 else (y0 - deep, y0)), x0 - wider, x1 + wider
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.map.width_m), min(y1, self.map.height_m)
        return (x0, y0, x1, y1) if x1 - x0 > 5 and y1 - y0 > 5 else None

    # ----------------------------------------------------------- what things cost

    def move_s(self, distance: float, start_m: float, end_m: float) -> float:
        """Seconds to climb, fly and come down. Long hops are flown high, clear of everything."""
        high = self.transit(distance, start_m, end_m)
        return (high - start_m + high - end_m) / self.drone.spec.climb_mps + distance / self.drone.spec.speed_mps

    def transit(self, distance: float, start_m: float, end_m: float) -> float:
        return max(start_m, end_m, self.wide_m if self.wide_m and distance > self.cruise_over_m else 0.0)

    def budget(self) -> float:
        """Seconds that can be spent before the drone is back home."""
        d = self.drone
        return d.spare_battery() + d.return_cost(d.x, d.y, d.altitude) - self.spare_s

    # ----------------------------------------------------------- visits

    def visit(self, name: str) -> Visit | None:
        """The best way to search one place now, or None if it cannot be done or would add nothing. For a place too
        big for one visit this is the part of it worth most."""
        if self.box(name) is None:
            return None
        names = self.parts.get(name) if self._too_big(name) else None
        options = [v for n in names or (name,) for altitude in self.altitudes if (v := self._exact(n, altitude))]
        return max(options, key=lambda v: v.finds / v.seconds, default=None)

    def _too_big(self, name: str) -> bool:
        return len(self._spots[name][self.altitudes[-1]]) > MOST_PHOTOS

    def ranked(self) -> list[Visit]:
        """The most worthwhile visits on the whole map, best first."""
        if self._table is None:
            self._table = {}
            for altitude in self.altitudes:
                names = [n for n in self._boxes if 0 < len(self._spots[n][altitude]) and not self._too_big(n)]
                spots = [self._spots[n][altitude] for n in names]
                sizes = np.array([len(s) for s in spots])
                self._table[altitude] = (names, np.concatenate(spots), np.cumsum(sizes) - sizes, sizes,
                                         np.array([s.mean(0) for s in spots]), np.array([np.ptp(s, 0).max() for s in spots]))
        d, guesses = self.drone, []
        for altitude, (names, spots, starts, sizes, centres, across) in self._table.items():
            wide, high = d.camera.footprint(altitude)
            gains = self.map.gains(spots, wide, high, self.map.sight.chance(d.camera.gsd(altitude)))
            kept = gains >= WORTH_KEEPING * np.repeat(np.maximum.reduceat(gains, starts), sizes)
            finds = np.add.reduceat(gains * kept, starts)
            photos = np.add.reduceat(kept.astype(int), starts)
            away = np.hypot(centres[:, 0] - d.x, centres[:, 1] - d.y)
            climbs = np.where(away > self.cruise_over_m, self.move_s(self.cruise_over_m + 1, d.altitude, altitude),
                              self.move_s(0, d.altitude, altitude))
            seconds = climbs + away / d.spec.speed_mps + photos * (d.spec.capture_s + high / d.spec.speed_mps)
            there_and_home = away + np.hypot(centres[:, 0] - d.home[0], centres[:, 1] - d.home[1]) - 2 * across
            reachable = (finds > 1e-6) & (there_and_home / d.spec.speed_mps <= self.budget())  # at the very best
            guesses += [(finds[i] / seconds[i], names[i], altitude, finds[i]) for i in np.flatnonzero(reachable)]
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

    def best(self) -> tuple[Visit | None, list[Visit]]:
        """The visit to make now, and the rest of the ranking.

        Most finds per second is the rule. Followed blindly it has one flaw: many small visits close by can each
        beat one large visit far away, until the battery no longer reaches the large one. So before a visit is
        chosen, the one with the most finds in all gets a last chance: if it can be made now but could not be
        made after the chosen visit, the drone goes there first."""
        ranked = self.ranked()
        if not ranked:
            return None, []
        first, d, budget = ranked[0], self.drone, self.budget()
        largest = max(ranked, key=lambda v: v.finds)
        still_fits = first.seconds + largest.seconds + d.return_cost(*largest.route[-1], largest.altitude) <= budget
        chosen = first if still_fits or largest.finds <= first.finds else largest
        return chosen, [v for v in ranked if v is not chosen]

    def _exact(self, name: str, altitude: float) -> Visit | None:
        d, spots = self.drone, self._spots[name][altitude]
        size, chance = d.camera.footprint(altitude), self.map.sight.chance(d.camera.gsd(altitude))
        if not len(spots):
            return None
        gains = self.map.gains(spots, *size, chance)
        if gains.max() <= 1e-6:
            return None
        route = [self._shifted((float(x), float(y)), size) for (x, y), gain in zip(spots, gains) if gain >= WORTH_KEEPING * gains.max()]
        here = d.x, d.y
        if math.dist(route[-1], here) < math.dist(route[0], here):
            route.reverse()
        away, box, budget = d.distance(here, route[0]), self._boxes[name], self.budget()
        wide_first = self.wants_wide_photo(box, away)
        seconds = self.move_s(away, d.altitude, altitude) + d.spec.capture_s * (1 + wide_first)
        taken = 1
        if seconds + d.return_cost(*route[0], altitude) > budget:
            return None
        for before, spot in zip(route, route[1:]):  # as many as the battery allows
            more = seconds + self.move_s(d.distance(before, spot), altitude, altitude) + d.spec.capture_s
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
        return self.wide_m is not None and away > self.cruise_over_m and not self.is_surveyed(box)

    def is_surveyed(self, box: Box) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in self.surveyed)

    def wide_route(self, box: Box, most: int = 4) -> list[Point]:
        """Where to take wide photos so that they show the whole place."""
        spots = lawnmower(box[2] - box[0], box[3] - box[1], self.drone.camera.footprint(self.wide_m), 0.0)
        spots = [(box[0] + x, box[1] + y) for x, y in spots]
        return [p for p in spots if not self.drone.banned(*p)][:most]
