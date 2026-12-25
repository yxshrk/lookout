"""The Canoas map as the experiments use it: photos from chosen spots, and people placed for measuring."""

import json
import math
import random
from pathlib import Path

import numpy as np

from lookout.missions import scenarios
from lookout.simulator.drone import SimulatedDrone
from lookout.simulator.people import open_ground

MAP = Path("data/canoas/drone-2024-05-26.tif")
CHART = Path("missions/maps/canoas.json")
DETECTOR = "runs/detector-mixed/checkpoint_best_total.pth"  # the detector in models.toml, made by `lookout train`
GSD = 0.03589374652578302  # the map's own metres per pixel
HEIGHTS = (33, 45, 60)  # metres
SHIFTS = ((0, 0), (2.5, 0), (6, 4), (-6, 4))  # four photos of the same people from slightly different spots
SEEDS = (101, 202)


def bare_map():
    """The mission settings and the map with nobody drawn on it."""
    return scenarios.load("canoas-rooftops"), scenarios.bare_ground(MAP, None)


def shoot(scene, settings, x: float, y: float, height: float):
    """The photo the drone would take from straight above (x, y)."""
    drone = SimulatedDrone(scene, settings.spec, settings.camera, settings.home, ())
    drone.x, drone.y, drone.altitude = x, y, height
    return drone.capture()


def centres_of(boxes, scores, frame) -> list[tuple[float, float, float]]:
    """The middle of every box on the map, in metres, with its score."""
    return [
        (*frame.to_world((x0 + x1) / 2, (y0 + y1) / 2), float(s))
        for (x0, y0, x1, y1), s in zip(np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float).ravel())
    ]


def window(ground, x: float, y: float, side_m: float, gsd: float = GSD) -> np.ndarray:
    """A square of the map round (x, y) metres, at full detail; black past the edge."""
    n = round(side_m / gsd)
    x0, y0 = round(x / gsd - n / 2), round(y / gsd - n / 2)
    height, width = ground.shape[:2]
    out = np.zeros((n, n, 3), np.uint8)
    top, bottom, left, right = max(0, y0), min(height, y0 + n), max(0, x0), min(width, x0 + n)
    if top < bottom and left < right:
        out[top - y0 : bottom - y0, left - x0 : right - x0] = np.asarray(ground[top:bottom, left:right])[..., :3]
    return out


def corners(draw, cx: float, cy: float, half: float, arm: float) -> None:
    """Four yellow corners round (cx, cy), in pixels: they mark a spot without covering it."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = cx + sx * half, cy + sy * half
            draw.line([(x, y), (x - sx * arm, y)], fill=(255, 230, 0), width=2)
            draw.line([(x, y), (x, y - sy * arm)], fill=(255, 230, 0), width=2)


def real_people() -> list[tuple[float, float]]:
    """Real people known on the map: those Claude Fable confirmed in judge/, then the residents two AI readers
    listed."""
    folder = Path(__file__).parent / "judge"
    said = json.loads((folder / "fable-answers.json").read_text())["answers"]
    out = [
        tuple(k["at"])
        for k in json.loads((folder / "fable-key.json").read_text())["key"]
        if not k["repeat"] and said[str(k["position"])]["answer"] == "person"
    ]
    for resident in json.loads(CHART.read_text())["bystanders"]:
        if all(math.dist(resident, p) > 1.5 for p in out):
            out.append(tuple(resident))
    return out


def mission_people() -> list[tuple[float, float]]:
    return [
        (p["x"], p["y"])
        for name in ("rooftops", "conflicting", "few-clues")
        for p in json.loads(Path(f"missions/canoas-{name}.json").read_text())["people"]
    ]


def is_open(ok: np.ndarray, cell: float, x: float, y: float) -> bool:
    """Whether a point is on the map and on open ground. `ok` says so for every cell of `cell` metres."""
    row, column = int(y / cell), int(x / cell)
    return 0 <= row < ok.shape[0] and 0 <= column < ok.shape[1] and bool(ok[row, column])


def groups(seed: int, count: int = 26) -> list[tuple[list[tuple[float, float, str]], tuple[float, float]]]:
    """`count` groups of six on open ground: ([(x, y, pose), ...], middle). Groups keep 70 m from each other and 60 m
    from the people of the missions."""
    R = random.Random(seed)
    _, bare = bare_map()
    ok, cell = open_ground(bare, 5.0)
    height, width = ok.shape
    out = []
    while len(out) < count:
        x, y = R.uniform(40, width * cell - 40), R.uniform(40, height * cell - 40)
        if any(math.dist((x, y), middle) < 70 for _, middle in out) or any(
            math.dist((x, y), p) < 60 for p in mission_people()
        ):
            continue
        group = []
        for pose in ("lying", "sitting", "standing") * 2:
            for _ in range(60):
                p = (x + R.uniform(-15, 15), y + R.uniform(-11, 11))
                if is_open(ok, cell, *p) and all(math.dist(p, q[:2]) > 5 for q in group):
                    group.append((*p, pose))
                    break
        if len(group) == 6:
            out.append((group, (x, y)))
    return out
