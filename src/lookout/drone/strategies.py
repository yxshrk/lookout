"""Search strategies: given a drone and a detector, decide where to look and
what to report.

Sweep is the baseline every smarter strategy has to beat: fly a fixed
back-and-forth ("lawnmower") pattern at one altitude, photograph the whole
area with some overlap, and report every detection above a threshold. It
stops early and flies home when the battery runs short.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..simulator.sim import BatteryLow, Drone, Frame
from ..vision.detect import Detector


@dataclass
class Report:
    """A sighting the strategy tells the search team about."""

    x: float  # metres
    y: float
    score: float
    t: float  # mission time of the first sighting
    frame: int
    hits: int = 1  # how many detections were merged into it


class Strategy:
    name: str

    def run(self, drone: Drone, detector: Detector) -> list[Report]:
        raise NotImplementedError


def lawnmower(width_m: float, height_m: float, footprint: tuple[float, float],
              overlap: float) -> list[tuple[float, float]]:
    """Photo centres covering the whole area row by row, alternating direction,
    starting in the top-left corner."""
    fw, fh = footprint

    def centres(span: float, size: float) -> list[float]:
        if span <= size:
            return [span / 2]
        n = math.ceil((span - size) / (size * (1 - overlap))) + 1
        return [float(v) for v in np.linspace(size / 2, span - size / 2, n)]

    xs, ys = centres(width_m, fw), centres(height_m, fh)
    return [(x, y) for i, y in enumerate(ys) for x in (xs if i % 2 == 0 else xs[::-1])]


def add_sightings(reports: list[Report], frame: Frame, detector: Detector,
                  threshold: float, merge_radius_m: float) -> None:
    """Run the detector on a photo and fold detections above the threshold into
    the report list. A detection near an existing report is the same object
    seen again (photos overlap), so it is merged rather than reported twice."""
    for d in detector.detect(frame):
        if d.score < threshold:
            continue
        x, y = frame.to_world(d.px, d.py)
        near = [r for r in reports if math.hypot(r.x - x, r.y - y) <= merge_radius_m]
        if near:
            r = min(near, key=lambda r: math.hypot(r.x - x, r.y - y))
            r.hits += 1
            if d.score > r.score:
                r.x, r.y, r.score = x, y, d.score
        else:
            reports.append(Report(x, y, d.score, frame.t, frame.index))


@dataclass
class Sweep(Strategy):
    altitude: float = 50.0
    overlap: float = 0.2
    threshold: float = 0.5
    merge_radius_m: float = 3.0

    @property
    def name(self) -> str:
        return f"sweep@{self.altitude:g}m"

    def run(self, drone: Drone, detector: Detector) -> list[Report]:
        reports: list[Report] = []
        try:
            drone.set_altitude(min(max(self.altitude, drone.min_altitude), drone.spec.max_altitude_m))
            footprint = drone.camera.footprint(drone.altitude)
            for x, y in lawnmower(drone.scene.width_m, drone.scene.height_m, footprint, self.overlap):
                drone.fly_to(x, y)
                add_sightings(reports, drone.capture(), detector, self.threshold, self.merge_radius_m)
        except BatteryLow:
            pass  # out of battery for the next leg: stop searching
        drone.return_home()
        return reports
