"""How much more ground can one battery photograph? Dry flights with other cameras (docs/design-log.md, section 23).

    PYTHONPATH=src python -m experiments.coverage.fly --part 0 4      # a quarter of the flights; run parts 0 to 3 side
    by side

A dry flight has the real planner, commander, battery and map, but no detector: nobody is ever seen. It takes about two
seconds. Lines go to flights-<part>.jsonl; score.py reads them.
"""

import argparse
import asyncio
import gc
import json
import math
import random
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from lookout import flight as code
from lookout import models
from lookout.missions import heldout, scenarios
from lookout.search.belief import chance_spotted
from lookout.simulator import drone as simulated
from lookout.vision.detect import Detector
from lookout.vision.scout import ColourScout
from lookout.vision.sight import Sight

HERE = Path(__file__).parent
MISSIONS = Path("missions/camera")  # made here from their seeds, not kept in the repository
SEEDS = range(9001, 9041)
MEDIUM = {
    "camera": {"width_px": 2560, "height_px": 1920},
    "rules": {"search_altitudes_m": (66.0, 90.0, 120.0), "look_altitudes_m": (66.0, 66.0)},
}
LARGE = {
    "camera": {"width_px": 4000, "height_px": 3000},
    "rules": {"search_altitudes_m": (103.0, 120.0), "look_altitudes_m": (103.0, 103.0)},
}
SETUPS = {
    "today": {},
    "no stop": {"drone": {"capture_s": 1.0}},
    "medium": MEDIUM,
    "large": LARGE,
    "medium, no stop": {**MEDIUM, "drone": {"capture_s": 1.0}},
    "large, no stop": {**LARGE, "drone": {"capture_s": 1.0}},
    "no stop, 0.1 s": {"drone": {"capture_s": 0.1}},
    "large, 0.1 s": {**LARGE, "drone": {"capture_s": 0.1}},
}


class Nobody(Detector):
    """A detector that sees no one. The search is planned with the shares measured with the second look."""

    sight = Sight(tuple(tuple(pair) for pair in models.read()["judge"]["claude-sonnet"]["sees"]))

    def detect(self, frame, lowest=None) -> list:
        return []


class Rereader(ColourScout):
    """The colour rules, which read the satellite picture once: every flight starts from the same one."""

    def __init__(self) -> None:
        self.read: tuple | None = None

    def analyse(self, image: np.ndarray, gsd: float) -> np.ndarray:
        if gsd < 0.3:  # a photo from the drone
            return super().analyse(image, gsd)
        if self.read is None or self.read[0] is not image:
            self.read = image, super().analyse(image, gsd)
        return self.read[1].copy()


SCOUT = Rereader()
load = lru_cache(maxsize=1)(scenarios.load)  # the 16 flights of a mission share its map and its drawn people


def view(scene, x, y, width_m, height_m, out_w, out_h, real=simulated.render_view) -> np.ndarray:
    """Only pictures from high up are looked at in a dry flight, by the colour rules. The others take no memory."""
    return real(scene, x, y, width_m, height_m, out_w, out_h) if width_m > 160 else black(out_w, out_h)


def black(wide: int, high: int) -> np.ndarray:
    return np.broadcast_to(np.uint8(0), (high, wide, 3))


def dry(mission: str, folder: Path, commander: str, setup: dict) -> code.Flight:
    s = load(mission, folder)
    s = replace(
        s,
        **{
            part: replace(getattr(s, name), **setup.get(part, {}))
            for part, name in (("camera", "camera"), ("rules", "rules"))
        },
        spec=replace(s.spec, **setup.get("drone", {})),
    )
    offered = models.read()
    chosen = {
        "commander": offered["commander"][commander],
        "high": offered["high"]["colour"],
        "low": offered["low"]["simulated"],
        "judge": offered["judge"]["none"],
    }
    models.high = lambda *_: SCOUT
    models.low, simulated.render_view = lambda *_: Nobody(), view
    code.jpeg = code.painted = lambda *_: b""
    flight = code.Flight(s, chosen, math.inf)
    asyncio.run(flight.run())
    if any(e["kind"] in ("crashed", "agent_lost") for e in flight.events) or not flight.drone.landed:
        raise RuntimeError(f"{mission}: the flight went wrong")
    for frame in flight.onboard.photos.values():  # 36 MB each with the large camera, and nobody looks at them again
        frame.image = black(*frame.image.shape[1::-1])
    return flight


def low_photos(flight: code.Flight) -> list[tuple[float, float, float, float, float]]:
    """x, y, width, height in metres and metres per pixel of every photo that is searched for people."""
    onboard = flight.onboard
    return [(f.x, f.y, f.width_m, f.height_m, f.gsd) for i, f in onboard.photos.items() if i not in onboard.covers]


def spotted(x: float, y: float, photos: list, sight: Sight) -> float:
    """The chance that somebody there is spotted in at least one of the photos, by the rule the search map uses."""
    chances = [sight.chance(g) for px, py, w, h, g in photos if abs(x - px) <= w / 2 and abs(y - py) <= h / 2]
    return float(chance_spotted(np.array(max(chances)), np.array(len(chances)))) if chances else 0.0


def ground_shown(photos: list, width_m: float, height_m: float, cell: float = 2.0) -> dict[str, float]:
    """Square kilometres shown at each sharpness (cm per pixel), each spot counted once, at its sharpest."""
    best = np.full((round(height_m / cell), round(width_m / cell)), np.inf)
    for x, y, w, h, g in photos:
        part = (
            slice(max(0, round((y - h / 2) / cell)), max(0, round((y + h / 2) / cell))),
            slice(max(0, round((x - w / 2) / cell)), max(0, round((x + w / 2) / cell))),
        )
        best[part] = np.minimum(best[part], g)
    seen = best[np.isfinite(best)]
    return {f"{g * 100:.1f}": round(float((seen == g).sum()) * cell**2 / 1e6, 5) for g in np.unique(seen)}


def spots(ground: heldout.Ground, count: int = 1000) -> list[tuple[str, float, float]]:
    """Where the generator could put somebody: a random place, then a random spot of open ground in it."""
    rng, out = random.Random(9000), []
    while len(out) < count:
        place = rng.choice(list(ground.boxes))
        out += [(place, *spot) for spot in ground.group(rng, place, 1) or ()]
    return out


def spoken_of(mission: dict) -> set[str]:
    """The places a report or the brief puts somebody in or calls empty, rightly or not. The generator never puts a
    person nobody reports in one of them."""
    keys = [mission["brief_key"], *(r["key"] for r in mission["reports"])]
    return {t["place"] for k in keys for t in k["targets"]} | {place for k in keys for place in k["cleared"]}


def make_missions(ground: heldout.Ground) -> None:
    MISSIONS.mkdir(exist_ok=True)
    for seed in SEEDS:
        path = MISSIONS / f"camera-{seed}.json"
        if not path.exists():
            mission = heldout.make(seed, ground)
            if wrong := heldout.problems(mission, ground):
                raise RuntimeError(f"seed {seed}: {wrong}")
            path.write_text(json.dumps(mission))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("N", "OF"))
    parser.add_argument("--make", action="store_true", help="only write the missions")
    args = parser.parse_args()
    ground = heldout.Ground(Path("."))
    make_missions(ground)
    if args.make:
        return
    anywhere, (part, of) = spots(ground), args.part
    with (HERE / f"flights-{part}.jsonl").open("w") as out:
        for seed in list(SEEDS)[part::of]:
            named = spoken_of(json.loads((MISSIONS / f"camera-{seed}.json").read_text()))
            for commander in ("rules", "perfect"):
                for name, setup in SETUPS.items():
                    flight = dry(f"camera-{seed}", MISSIONS, commander, setup)
                    photos, scene, s = low_photos(flight), flight.scenario.scene, Nobody.sight
                    chance = [spotted(x, y, photos, s) for place, x, y in anywhere if place not in named]
                    people = [
                        {"mentioned": m, "chance": round(spotted(p.x, p.y, photos, s), 4)}
                        for p, m in zip(scene.persons, flight.scenario.mentioned, strict=True)
                    ]
                    out.write(
                        json.dumps(
                            {
                                "setup": name,
                                "commander": commander,
                                "mission": seed,
                                "photos": len(photos),
                                "km": round(flight.drone.distance_m / 1000, 2),
                                "km2": ground_shown(photos, scene.width_m, scene.height_m),
                                "map_km2": round(scene.width_m * scene.height_m / 1e6, 4),
                                "elsewhere_shown": round(float(np.mean([c > 0 for c in chance])), 4),
                                "elsewhere_spotted": round(float(np.mean(chance)), 5),
                                "people": people,
                            }
                        )
                        + "\n"
                    )
                    out.flush()
                    del flight, scene
                    gc.collect()  # a flight's parts point at each other, so Python would keep it for a while


if __name__ == "__main__":
    main()
