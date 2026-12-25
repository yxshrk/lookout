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

from ..aircraft import BatteryLow, Camera, DroneSpec, Frame, GuardrailError, OutOfTime
from ..geometry import Box, Point, crosses
from .scene import Scene


def render_view(
    scene: Scene, x: float, y: float, width_m: float, height_m: float, out_w: int, out_h: int
) -> np.ndarray:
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
        canvas[sy0 - iy0 : sy1 - iy0, sx0 - ix0 : sx1 - ix0] = scene.image[sy0:sy1, sx0:sx1]
    view = Image.fromarray(canvas).resize(
        (out_w, out_h), Image.Resampling.BOX, box=(x0 - ix0, y0 - iy0, x1 - ix0, y1 - iy0)
    )
    return np.asarray(view)


@dataclass
class SimulatedDrone:
    scene: Scene
    spec: DroneSpec = field(default_factory=DroneSpec)
    camera: Camera = field(default_factory=Camera)
    home: Point = (0.0, 0.0)
    no_fly: tuple[Box, ...] = ()

    def __post_init__(self) -> None:
        self.min_altitude = max(self.spec.min_altitude_m, self.camera.altitude_for_gsd(self.scene.gsd))
        if self.min_altitude > self.spec.max_altitude_m:
            raise ValueError(
                f"scene is too coarse to fly over: lowest useful altitude "
                f"{self.min_altitude:.0f} m is above the {self.spec.max_altitude_m:.0f} m ceiling"
            )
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
            raise GuardrailError(
                f"altitude {altitude:.1f} m is outside the allowed "
                f"{self.min_altitude:.1f}–{self.spec.max_altitude_m:.0f} m"
            )
        self._spend(abs(altitude - self.altitude) / self.spec.climb_mps, self.x, self.y, altitude)
        self.altitude = altitude
        self._log("altitude")

    def fly_to(self, x: float, y: float) -> None:
        if not self._inside(x, y):
            raise GuardrailError(
                f"({x:.1f}, {y:.1f}) is outside the search area "
                f"(0–{self.scene.width_m:.0f} × 0–{self.scene.height_m:.0f} m)"
            )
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

    @property
    def area(self) -> tuple[float, float]:
        return self.scene.width_m, self.scene.height_m

    @property
    def ground(self) -> np.ndarray | None:
        return self.scene.valid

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
            raise BatteryLow(
                f"not enough battery: this would leave {left:.0f} s, "
                f"and {needed:.0f} s is needed to get home with the reserve"
            )
        limit = self.spec.time_limit_s
        if limit is not None and self.t + seconds + self.return_cost(x, y, altitude) > limit:
            raise OutOfTime(f"not enough time: the drone must be home by {limit:.0f} s")
        self.battery = left
        self.t += seconds

    def _log(self, kind: str, **extra) -> None:
        self.events.append(
            {
                "type": kind,
                "t": round(self.t, 2),
                "x": round(self.x, 2),
                "y": round(self.y, 2),
                "altitude": round(self.altitude, 2),
                "battery_s": round(self.battery, 2),
                **extra,
            }
        )
