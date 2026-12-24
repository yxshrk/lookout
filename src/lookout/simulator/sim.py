"""A simulated drone with a downward-facing camera and a battery.

The drone flies over a Scene. Its camera always outputs the same number of
pixels, so flying higher shows more ground in less detail: at altitude h the
camera sees a strip 2·h·tan(fov/2) metres wide, and each output pixel covers
that width divided by the sensor width. The lowest allowed altitude is where
one camera pixel equals one pixel of the source image, since the simulator
cannot invent detail the photo does not have.

Every action costs battery time. The safety limits (stay inside the search
area, keep enough battery to fly home plus a reserve) are enforced here, in
the simulator, rather than left to whatever is flying it. An action that
would break one raises GuardrailError and changes nothing.

No-fly zones are enforced the same way: the drone cannot enter one, a straight
line through one is refused, and the cost of getting home counts the way round.

Simplifications: the ground is flat, the camera points straight down, there
is no wind, and take-off and landing cost only the climb or descent time.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .scene import Scene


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
        return (self.x + (px - self.image.shape[1] / 2) * self.gsd,
                self.y + (py - self.image.shape[0] / 2) * self.gsd)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x) / self.gsd + self.image.shape[1] / 2,
                (y - self.y) / self.gsd + self.image.shape[0] / 2)

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.x) <= self.width_m / 2 and abs(y - self.y) <= self.height_m / 2


def render_view(scene: Scene, x: float, y: float, width_m: float, height_m: float,
                out_w: int, out_h: int) -> np.ndarray:
    """What a camera centred over (x, y) sees: the ground rectangle resampled
    to the sensor size. Ground outside the scene comes out black."""
    g = scene.gsd
    x0, y0 = (x - width_m / 2) / g, (y - height_m / 2) / g
    x1, y1 = (x + width_m / 2) / g, (y + height_m / 2) / g
    ix0, iy0, ix1, iy1 = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    h, w = scene.image.shape[:2]
    canvas = np.zeros((iy1 - iy0, ix1 - ix0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(ix0, 0), max(iy0, 0), min(ix1, w), min(iy1, h)
    if sx0 < sx1 and sy0 < sy1:
        canvas[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = scene.image[sy0:sy1, sx0:sx1]
    view = Image.fromarray(canvas).resize(
        (out_w, out_h), Image.Resampling.BOX, box=(x0 - ix0, y0 - iy0, x1 - ix0, y1 - iy0))
    return np.asarray(view)


Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in metres


def crosses(a: Point, b: Point, box: Box) -> bool:
    """Whether the straight line from a to b passes through the inside of a box."""
    enter, leave = 0.0, 1.0
    for start, change, low, high in ((a[0], b[0] - a[0], box[0], box[2]), (a[1], b[1] - a[1], box[1], box[3])):
        if abs(change) < 1e-9:
            if not low < start < high:
                return False
        else:
            near, far = sorted(((low - start) / change, (high - start) / change))
            enter, leave = max(enter, near), min(leave, far)
    return leave - enter > 1e-9


@dataclass
class Drone:
    scene: Scene
    spec: DroneSpec = field(default_factory=DroneSpec)
    camera: Camera = field(default_factory=Camera)
    home: Point = (0.0, 0.0)
    no_fly: tuple[Box, ...] = ()

    def __post_init__(self) -> None:
        self.min_altitude = max(self.spec.min_altitude_m, self.camera.altitude_for_gsd(self.scene.gsd))
        if self.min_altitude > self.spec.max_altitude_m:
            raise ValueError(f"scene is too coarse to fly over: lowest useful altitude "
                             f"{self.min_altitude:.0f} m is above the {self.spec.max_altitude_m:.0f} m ceiling")
        if not self._inside(*self.home):
            raise ValueError("home must be inside the search area")
        if self.banned(*self.home):
            raise ValueError("home must be outside every no-fly zone")
        gap = 2.0  # how far the way round stays clear of a zone
        corners = [(x, y) for x0, y0, x1, y1 in self.no_fly for x in (x0 - gap, x1 + gap) for y in (y0 - gap, y1 + gap)]
        self._corners = [c for c in corners if self._inside(*c) and not self.banned(*c)]
        self.x, self.y = self.home
        self.altitude = 0.0  # on the ground at home
        self.battery = self.spec.battery_s
        self.t = 0.0
        self.distance_m = 0.0
        self.frames = 0
        self.landed = False
        self.events: list[dict] = []  # everything the drone did, for scoring and replay

    # ----------------------------------------------------------- actions

    def set_altitude(self, altitude: float) -> None:
        if not self.min_altitude <= altitude <= self.spec.max_altitude_m:
            raise GuardrailError(f"altitude {altitude:.1f} m is outside the allowed "
                                 f"{self.min_altitude:.1f}–{self.spec.max_altitude_m:.0f} m")
        self._spend(abs(altitude - self.altitude) / self.spec.climb_mps, self.x, self.y, altitude)
        self.altitude = altitude
        self._log("altitude")

    def fly_to(self, x: float, y: float) -> None:
        if not self._inside(x, y):
            raise GuardrailError(f"({x:.1f}, {y:.1f}) is outside the search area "
                                 f"(0–{self.scene.width_m:.0f} × 0–{self.scene.height_m:.0f} m)")
        if any(crosses((self.x, self.y), (x, y), zone) for zone in self.no_fly):
            raise GuardrailError(f"the way to ({x:.1f}, {y:.1f}) crosses a no-fly zone")
        self._require_airborne()
        d = math.hypot(x - self.x, y - self.y)
        self._spend(d / self.spec.speed_mps, x, y, self.altitude)
        self.x, self.y = x, y
        self.distance_m += d
        self._log("fly")

    def capture(self) -> Frame:
        self._require_airborne()
        self._spend(self.spec.capture_s, self.x, self.y, self.altitude)
        w_m, h_m = self.camera.footprint(self.altitude)
        image = render_view(self.scene, self.x, self.y, w_m, h_m, self.camera.width_px, self.camera.height_px)
        frame = Frame(self.frames, image, self.x, self.y, self.altitude, self.camera.gsd(self.altitude), self.t)
        self.frames += 1
        self._log("capture", frame=frame.index, width_m=w_m, height_m=h_m)
        return frame

    def return_home(self) -> None:
        """Fly home and land. Always allowed: this is what the reserve is for."""
        if self.landed:
            return
        cost = self.return_cost(self.x, self.y, self.altitude)
        self.distance_m += self.distance((self.x, self.y), self.home)
        self.battery -= cost
        self.t += cost
        self.x, self.y = self.home
        self.altitude = 0.0
        self.landed = True
        self._log("landed")

    # ----------------------------------------------------------- queries

    def banned(self, x: float, y: float) -> bool:
        return any(x0 < x < x1 and y0 < y < y1 for x0, y0, x1, y1 in self.no_fly)

    def path(self, a: Point, b: Point) -> list[Point] | None:
        """The shortest way from a to b around the no-fly zones, as the points to fly to. None if there is none."""
        if not any(crosses(a, b, zone) for zone in self.no_fly):
            return [b]
        queue, done = [(0.0, a, [])], set()
        while queue:
            length, at, way = heapq.heappop(queue)
            if at == b:
                return way
            if at in done:
                continue
            done.add(at)
            for to in (*self._corners, b):
                if to not in done and not any(crosses(at, to, zone) for zone in self.no_fly):
                    heapq.heappush(queue, (length + math.dist(at, to), to, [*way, to]))
        return None

    def distance(self, a: Point, b: Point) -> float:
        """Metres to fly from a to b, around any no-fly zone."""
        path = self.path(a, b)
        return math.inf if path is None else sum(math.dist(p, q) for p, q in zip([a, *path], path))

    def return_cost(self, x: float, y: float, altitude: float) -> float:
        """Seconds of battery to fly from here to home and land."""
        return self.distance((x, y), self.home) / self.spec.speed_mps + altitude / self.spec.climb_mps

    def spare_battery(self) -> float:
        """Seconds that can still be spent on searching from where the drone is now,
        within both the battery and the mission's time limit."""
        home = self.return_cost(self.x, self.y, self.altitude)
        spare = self.battery - home - self.spec.reserve_s
        return spare if self.spec.time_limit_s is None else min(spare, self.spec.time_limit_s - self.t - home)

    def status(self) -> dict:
        return {
            "x": round(self.x, 2), "y": round(self.y, 2), "altitude": round(self.altitude, 2),
            "battery_s": round(self.battery, 1), "spare_battery_s": round(self.spare_battery(), 1),
            "t": round(self.t, 1), "frames": self.frames, "landed": self.landed,
            "footprint_m": [round(v, 1) for v in self.camera.footprint(self.altitude)],
            "altitude_limits_m": [round(self.min_altitude, 1), self.spec.max_altitude_m],
            "area_m": [round(self.scene.width_m, 1), round(self.scene.height_m, 1)],
        }

    # ----------------------------------------------------------- internals

    def _inside(self, x: float, y: float) -> bool:
        return 0 <= x <= self.scene.width_m and 0 <= y <= self.scene.height_m

    def _require_airborne(self) -> None:
        if self.landed:
            raise GuardrailError("the drone has landed; the mission is over")
        if self.altitude < self.min_altitude:
            raise GuardrailError("take off first: set an altitude")

    def _spend(self, seconds: float, x: float, y: float, altitude: float) -> None:
        if self.landed:
            raise GuardrailError("the drone has landed; the mission is over")
        left = self.battery - seconds
        needed = self.return_cost(x, y, altitude) + self.spec.reserve_s
        if left < needed:
            raise BatteryLow(f"not enough battery: this would leave {left:.0f} s, "
                                 f"and {needed:.0f} s is needed to get home with the reserve")
        limit = self.spec.time_limit_s
        if limit is not None and self.t + seconds + self.return_cost(x, y, altitude) > limit:
            raise OutOfTime(f"not enough time: the drone must be home by {limit:.0f} s")
        self.battery = left
        self.t += seconds

    def _log(self, kind: str, **extra) -> None:
        self.events.append({"type": kind, "t": round(self.t, 2), "x": round(self.x, 2),
                            "y": round(self.y, 2), "altitude": round(self.altitude, 2),
                            "battery_s": round(self.battery, 2), **extra})
