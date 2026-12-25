"""What a drone is to the rest of the code: its camera, its limits, the photos it takes, and what it can be asked to do.

Nothing here knows about the simulator. The simulated drone (simulator/drone.py) is one kind of `Drone`. To fly a real
one, write a class with the same methods on top of its flight controller, and give that to `Onboard` instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .geometry import Point


class GuardrailError(RuntimeError):
    """The requested action would break a safety limit; nothing was done."""


class BatteryLow(GuardrailError):
    """Not enough battery to do this and still get home with the reserve."""


class OutOfTime(BatteryLow):
    """The action would bring the drone home after the mission's time limit."""


@dataclass(frozen=True)
class Camera:
    hfov_deg: float = 70.0
    width_px: int = 640
    height_px: int = 480

    def footprint(self, altitude: float) -> tuple[float, float]:
        """Ground area seen at this altitude, (width, height) in metres."""
        w = 2 * altitude * math.tan(math.radians(self.hfov_deg) / 2)
        return w, w * self.height_px / self.width_px

    def gsd(self, altitude: float) -> float:
        """Metres of ground per output pixel at this altitude."""
        return self.footprint(altitude)[0] / self.width_px

    def altitude_for_gsd(self, gsd: float) -> float:
        return gsd * self.width_px / (2 * math.tan(math.radians(self.hfov_deg) / 2))


@dataclass(frozen=True)
class DroneSpec:
    speed_mps: float = 10.0
    climb_mps: float = 3.0
    capture_s: float = 2.0  # hover, stabilise and take one photo
    battery_s: float = 600.0  # total flight time
    reserve_s: float = 30.0  # never planned into; left for landing safely
    time_limit_s: float | None = None  # be back by then, whatever the battery says
    min_altitude_m: float = 10.0
    max_altitude_m: float = 120.0


@dataclass
class Frame:
    """One photo from the drone, with what is needed to map pixels to the ground."""

    index: int
    image: np.ndarray  # (height_px, width_px, 3) uint8
    x: float  # ground point under the camera, metres
    y: float
    altitude: float
    gsd: float  # metres per pixel in this photo
    t: float  # mission time when taken, seconds

    @property
    def width_m(self) -> float:
        return self.image.shape[1] * self.gsd

    @property
    def height_m(self) -> float:
        return self.image.shape[0] * self.gsd

    def to_world(self, px: float, py: float) -> tuple[float, float]:
        return (self.x + (px - self.image.shape[1] / 2) * self.gsd, self.y + (py - self.image.shape[0] / 2) * self.gsd)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x) / self.gsd + self.image.shape[1] / 2, (y - self.y) / self.gsd + self.image.shape[0] / 2)

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.x) <= self.width_m / 2 and abs(y - self.y) <= self.height_m / 2


class Drone(Protocol):
    """Everything that is asked of a drone. An action that would break a safety limit raises GuardrailError and changes
    nothing."""

    spec: DroneSpec
    camera: Camera
    home: Point
    min_altitude: float  # the lowest it may fly, metres

    x: float  # where it is now, metres
    y: float
    altitude: float
    battery: float  # seconds of flight left
    t: float  # seconds since the mission began
    distance_m: float  # flown so far
    landed: bool

    @property
    def area(self) -> tuple[float, float]:
        """Width and height of the search area in metres."""

    @property
    def ground(self) -> np.ndarray | None:
        """A grid over the search area: True where there is ground to search. None means everywhere."""

    def set_altitude(self, altitude: float) -> None: ...

    def fly_to(self, x: float, y: float) -> None: ...

    def capture(self) -> Frame: ...

    def return_home(self) -> None:
        """Fly home and land. Always allowed: this is what the reserve is for."""

    def banned(self, x: float, y: float) -> bool:
        """Whether this point is in a no-fly zone."""

    def distance(self, a: Point, b: Point) -> float:
        """Metres to fly from a to b, around any no-fly zone."""

    def path(self, a: Point, b: Point) -> list[Point] | None:
        """The shortest way from a to b around the no-fly zones, as the points to fly to. None if there is none."""

    def return_cost(self, x: float, y: float, altitude: float) -> float:
        """Seconds of battery to fly from here to home and land."""

    def spare_battery(self) -> float:
        """Seconds that can still be spent on searching from where the drone is now."""
