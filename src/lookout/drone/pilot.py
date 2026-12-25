"""Flying: one tick at a time towards a stop or home, and what a stop costs. It knows nothing of people."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from ..aircraft import Drone
from ..geometry import Point
from .rules import Rules


@dataclass(frozen=True)
class Stop:
    """Where the next photo is taken."""

    x: float
    y: float
    altitude: float
    # own: looking for people. wide: from high up. check: a closer look at somebody
    why: Literal["own", "wide", "check"]


class Pilot:
    def __init__(self, drone: Drone, rules: Rules, high: bool) -> None:
        """`high`: long hops are flown at the wide altitude, and end with a wide photo."""
        self.drone, self.rules = drone, rules
        self.altitudes = sorted({self.allowed(a) for a in rules.search_altitudes_m})
        self.wide_m = self.allowed(rules.wide_altitude_m) if high else None

    # ----------------------------------------------------------- what things cost

    def allowed(self, altitude: float) -> float:
        """The nearest height the drone may fly at."""
        return min(max(altitude, self.drone.min_altitude), self.drone.spec.max_altitude_m)

    def transit(self, distance: float, start_m: float, end_m: float) -> float:
        """How high to fly a hop. Long ones are flown high, clear of everything."""
        return max(start_m, end_m, self.wide_m if self.wide_m and distance > self.rules.cruise_over_m else 0.0)

    def move_s(self, distance: float, start_m: float, end_m: float) -> float:
        """Seconds to climb, fly and come down."""
        high = self.transit(distance, start_m, end_m)
        return (high - start_m + high - end_m) / self.drone.spec.climb_mps + distance / self.drone.spec.speed_mps

    def budget(self) -> float:
        """Seconds that can be spent before the drone is back home."""
        d = self.drone
        return d.spare_battery() + d.return_cost(d.x, d.y, d.altitude) - self.rules.spare_s

    def can_reach(self, stop: Stop) -> bool:
        """Whether the drone can take a photo there and still get home."""
        d = self.drone
        away = d.distance((d.x, d.y), (stop.x, stop.y))
        seconds = self.move_s(away, d.altitude, stop.altitude) + d.spec.capture_s
        return seconds + d.return_cost(stop.x, stop.y, stop.altitude) <= self.budget()

    # ----------------------------------------------------------- one tick of flying

    def fly_toward(self, stop: Stop) -> bool:
        """One stretch of climbing or flying. False once the drone is there."""
        d, tick = self.drone, self.rules.tick_s
        away = d.distance((d.x, d.y), (stop.x, stop.y))
        height = self.transit(away, d.altitude, stop.altitude) if away > 1e-6 else stop.altitude
        climb = height - d.altitude
        if abs(climb) > 1e-6:
            limit = d.spec.climb_mps * tick
            reached = d.altitude + min(max(climb, -limit), limit)
            d.set_altitude(height if abs(climb) <= limit else max(reached, min(d.min_altitude, height)))
            return True
        if away > 1e-6:
            self._fly_along(d.path((d.x, d.y), (stop.x, stop.y)))
            return True
        return False

    def fly_home(self) -> bool:
        """One stretch of flying home. False once the drone is so close that it can land."""
        d = self.drone
        if d.distance((d.x, d.y), d.home) <= d.spec.speed_mps * self.rules.tick_s or d.altitude == 0:
            return False
        self._fly_along(d.path((d.x, d.y), d.home))
        return True

    def _fly_along(self, path: list[Point]) -> None:
        """One tick of flying toward the next point of a path."""
        d, (x, y) = self.drone, path[0]
        part = min(1.0, d.spec.speed_mps * self.rules.tick_s / max(math.hypot(x - d.x, y - d.y), 1e-9))
        d.fly_to(*((x, y) if part == 1 else (d.x + (x - d.x) * part, d.y + (y - d.y) * part)))
