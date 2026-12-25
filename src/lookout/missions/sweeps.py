"""Plain sweeps: flying one end to end, and comparing several over many scenes."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..aircraft import BatteryLow, Camera, Drone, DroneSpec, Frame
from ..drone.news import ReportedPerson
from ..geometry import lawnmower
from ..simulator.drone import SimulatedDrone
from ..simulator.scene import Scene
from ..vision.detect import Detector
from .scoring import FIND_M, Score, score_reports


def add_sightings(
    reports: list[ReportedPerson], frame: Frame, detector: Detector, threshold: float, merge_radius_m: float
) -> None:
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
            reports.append(ReportedPerson(x, y, d.score, frame.t, frame.index))


@dataclass
class Sweep:
    """The baseline every smarter search has to beat: fly back and forth over the whole area at one altitude, and report
    every detection above a threshold. It stops early and flies home when the battery runs short."""

    altitude: float = 50.0
    overlap: float = 0.2
    threshold: float = 0.5
    merge_radius_m: float = 3.0

    @property
    def name(self) -> str:
        return f"sweep@{self.altitude:g}m"

    def run(self, drone: Drone, detector: Detector) -> list[ReportedPerson]:
        reports: list[ReportedPerson] = []
        try:
            drone.set_altitude(min(max(self.altitude, drone.min_altitude), drone.spec.max_altitude_m))
            footprint = drone.camera.footprint(drone.altitude)
            for x, y in lawnmower(*drone.area, footprint, self.overlap):
                drone.fly_to(x, y)
                add_sightings(reports, drone.capture(), detector, self.threshold, self.merge_radius_m)
        except BatteryLow:
            pass  # out of battery for the next leg: stop searching
        drone.return_home()
        return reports


@dataclass
class MissionResult:
    scene: str
    strategy: str
    reports: list[ReportedPerson]
    score: Score
    battery_used_s: float
    flight_time_s: float
    distance_m: float
    frames: int
    coverage: float  # share of the search area that appeared in at least one photo
    events: list[dict] = field(repr=False)

    @property
    def first_find_s(self) -> float | None:
        """Mission time of the earliest report that was a real person."""
        times = [self.reports[ri].t for ri, _ in self.score.matches]
        return min(times) if times else None

    def summary(self) -> dict:
        return {
            "scene": self.scene,
            "strategy": self.strategy,
            "people": self.score.total,
            "found": self.score.found,
            "false_alarms": self.score.false_alarms,
            "recall": round(self.score.recall, 3),
            "precision": round(self.score.precision, 3),
            "first_find_s": None if self.first_find_s is None else round(self.first_find_s, 1),
            "battery_used_s": round(self.battery_used_s, 1),
            "flight_time_s": round(self.flight_time_s, 1),
            "distance_m": round(self.distance_m, 1),
            "frames": self.frames,
            "coverage": round(self.coverage, 3),
        }

    def to_dict(self) -> dict:
        return {
            **self.summary(),
            "reports": [asdict(r) for r in self.reports],
            "matches": self.score.matches,
            "events": self.events,
        }


def run_mission(
    scene: Scene,
    strategy: Sweep,
    detector: Detector,
    spec: DroneSpec | None = None,
    camera: Camera | None = None,
    home: tuple[float, float] = (0.0, 0.0),
    match_radius_m: float = FIND_M,
) -> MissionResult:
    drone = SimulatedDrone(scene, spec or DroneSpec(), camera or Camera(), home)
    reports = strategy.run(drone, detector)
    drone.return_home()  # in case the strategy did not
    return MissionResult(
        scene=scene.name,
        strategy=strategy.name,
        reports=reports,
        score=score_reports(reports, scene.persons, match_radius_m),
        battery_used_s=drone.spec.battery_s - drone.battery,
        flight_time_s=drone.t,
        distance_m=drone.distance_m,
        frames=drone.frames,
        coverage=coverage(scene, drone.events),
        events=drone.events,
    )


def coverage(scene: Scene, events: list[dict], cell_m: float = 1.0) -> float:
    """Share of the search area inside at least one photo, on a 1 m grid.
    For real imagery the area is only the mapped ground, not the blank
    corners of the image around it."""
    nx, ny = max(1, round(scene.width_m / cell_m)), max(1, round(scene.height_m / cell_m))
    seen = np.zeros((ny, nx), bool)
    area = np.ones((ny, nx), bool)
    if scene.valid is not None:
        k = scene.valid.shape[1] / nx  # source pixels per grid cell
        rows = np.minimum((np.arange(ny) * k + k / 2).astype(int), scene.valid.shape[0] - 1)
        cols = np.minimum((np.arange(nx) * k + k / 2).astype(int), scene.valid.shape[1] - 1)
        area = scene.valid[np.ix_(rows, cols)]
    for e in events:
        if e["type"] != "capture":
            continue
        x0, x1 = (e["x"] - e["width_m"] / 2) / cell_m, (e["x"] + e["width_m"] / 2) / cell_m
        y0, y1 = (e["y"] - e["height_m"] / 2) / cell_m, (e["y"] + e["height_m"] / 2) / cell_m
        seen[max(0, round(y0)) : max(0, round(y1)), max(0, round(x0)) : max(0, round(x1))] = True
    return float(seen[area].mean()) if area.any() else 0.0


def benchmark(
    scenes: Iterable[Scene],
    strategies: list[Sweep],
    make_detector: Callable[[Scene, int], Detector],
    seed: int = 0,
    **mission_kwargs,
) -> list[MissionResult]:
    """Run every strategy on every scene. Each strategy gets a fresh detector
    with the same seed, so they face the same detector behaviour."""
    results = []
    for scene in scenes:
        for strategy in strategies:
            results.append(run_mission(scene, strategy, make_detector(scene, seed), **mission_kwargs))
    return results


def aggregate(results: list[MissionResult]) -> list[dict]:
    """Per-strategy totals and means, in the order strategies first appear."""
    by_strategy: dict[str, list[MissionResult]] = {}
    for r in results:
        by_strategy.setdefault(r.strategy, []).append(r)
    rows = []
    for name, rs in by_strategy.items():
        people = sum(r.score.total for r in rs)
        found = sum(r.score.found for r in rs)
        alarms = sum(r.score.false_alarms for r in rs)
        finds = [r.first_find_s for r in rs if r.first_find_s is not None]
        rows.append(
            {
                "strategy": name,
                "missions": len(rs),
                "people": people,
                "found": found,
                "recall": round(found / people, 3) if people else None,
                "false_alarms_per_mission": round(alarms / len(rs), 2),
                "precision": round(found / (found + alarms), 3) if found + alarms else None,
                "coverage": round(statistics.mean(r.coverage for r in rs), 3),
                "battery_used_s": round(statistics.mean(r.battery_used_s for r in rs), 1),
                "first_find_s": round(statistics.median(finds), 1) if finds else None,
            }
        )
    return rows


def save_results(results: list[MissionResult], rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    (out / "missions.json").write_text(json.dumps([r.summary() for r in results], indent=2))
    (out / "summary.md").write_text(markdown_table(rows))


def markdown_table(rows: list[dict]) -> str:
    headers = [
        "Strategy",
        "Missions",
        "People found",
        "Recall",
        "False alarms / mission",
        "Precision",
        "Area covered",
        "Battery used (s)",
        "Median first find (s)",
    ]
    keys = [
        "strategy",
        "missions",
        "found",
        "recall",
        "false_alarms_per_mission",
        "precision",
        "coverage",
        "battery_used_s",
        "first_find_s",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        cells = []
        for k in keys:
            v = row[k]
            if k == "found":
                v = f"{row['found']}/{row['people']}"
            elif k == "coverage":
                v = f"{v:.0%}"
            cells.append("–" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
