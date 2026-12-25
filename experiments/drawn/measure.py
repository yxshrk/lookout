"""How often the detector that flies spots a drawn person in one photo.

312 people drawn as the missions draw them, in 52 groups of six on open ground of the Canoas map, are photographed from
33, 45 and 60 m and from four slightly shifted spots. One counts as spotted when a box of 0.62 or more has its middle
within 1.5 m, and the same photo of the bare map has no such box there.

    PYTHONPATH=src python -m experiments.drawn.measure run      about 15 minutes on a laptop GPU; writes spotted.json
    python -m experiments.drawn.measure score                   prints the table and writes it to measure.txt
"""

import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

from experiments.common import (
    CHART,
    DETECTOR,
    HEIGHTS,
    SEEDS,
    SHIFTS,
    bare_map,
    centres_of,
    groups,
    is_open,
    mission_people,
    real_people,
    shoot,
)

HERE = Path(__file__).parent
CUT, NEAR = 0.62, 1.5
SHARES = {"standing": 0.40, "sitting": 0.33, "lying": 0.27 * 2 / 3, "lying-back": 0.27 / 3}


def people_for(seed: int) -> list[dict]:
    """Six people near the middle of every group: at least 5 m from each other and from everybody else on the map."""
    from lookout.simulator.people import open_ground

    ok, cell = open_ground(bare_map()[1], 5.0)
    avoid, clothes = real_people() + mission_people(), json.loads(CHART.read_text())["clothes"]
    R, out = random.Random(seed + 1000), []
    for group, (_, (x, y)) in enumerate(groups(seed)):
        spots = []
        while len(spots) < 6:
            p = x + R.uniform(-15, 15), y + R.uniform(-11, 11)
            if is_open(ok, cell, *p) and all(math.dist(p, q) > 5 for q in spots + avoid):
                spots.append(p)
        for px, py in spots:
            pose = R.choices(list(SHARES), weights=list(SHARES.values()))[0]
            out.append(dict(x=px, y=py, group=group, pose=pose, wearing=clothes[R.randrange(len(clothes))]))
    return out


def scene_with(people: list[dict], seed: int):
    from lookout.simulator.figures import Light
    from lookout.simulator.people import place_people_at

    spots = [(p["x"], p["y"], p["pose"], tuple(p["wearing"])) for p in people]
    return place_people_at(bare_map()[1], spots, 0, seed, light=Light(**json.loads(CHART.read_text())["light"]))


def run() -> None:
    from lookout.vision.trained_detector import TrainedDetector

    (settings, bare), eyes, rows = bare_map(), TrainedDetector(DETECTOR, CUT), []
    for seed in SEEDS:
        people = people_for(seed)
        scene = scene_with(people, seed)
        spotted = [{} for _ in people]
        for h in HEIGHTS:
            for dx, dy in SHIFTS:
                for g, (_, (x, y)) in enumerate(groups(seed)):
                    seen = {}
                    for name, ground in (("drawn", scene), ("bare", bare)):
                        frame = shoot(ground, settings, x + dx, y + dy, h)
                        seen[name] = centres_of(*eyes.boxes(frame.image), frame)
                    for person, marks in zip(people, spotted):
                        if person["group"] == g:
                            near = {
                                name: any(math.dist(b[:2], (person["x"], person["y"])) < NEAR for b in boxes)
                                for name, boxes in seen.items()
                            }
                            marks[str(h)] = marks.get(str(h), "") + (
                                "-" if near["bare"] else "1" if near["drawn"] else "0"
                            )
        rows += [dict(seed=seed, group=p["group"], pose=p["pose"], **marks) for p, marks in zip(people, spotted)]
    (HERE / "spotted.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")


def rate(rows: list[dict], height: str) -> float:
    looks = "".join(r[height] for r in rows)
    return looks.count("1") / max(looks.count("0") + looks.count("1"), 1)


def score() -> None:
    rows = json.loads((HERE / "spotted.json").read_text())
    by = {}
    for r in rows:
        by.setdefault((r["seed"], r["group"]), []).append(r)
    whole, rng = list(by.values()), np.random.default_rng(3)
    out = [
        f"{len(rows)} drawn people, four photos each from every height. Share spotted in one photo, 90% range "
        "from drawing the groups again."
    ]
    for h in map(str, HEIGHTS):
        draws = [rate([r for i in rng.integers(len(whole), size=len(whole)) for r in whole[i]], h) for _ in range(2000)]
        low, high = np.percentile(draws, [5, 95])
        poses = "   ".join(f"{pose} {rate([r for r in rows if r['pose'] == pose], h):.0%}" for pose in SHARES)
        out.append(f"  {h} m: {rate(rows, h):.0%} ({low:.0%} to {high:.0%})   {poses}")
    clean = [r["33"] for r in rows if "-" not in r["33"]]
    chance = [
        np.mean(
            [any(looks[k] == "1" for k in chosen) for looks in clean for chosen in itertools.combinations(range(4), n)]
        )
        for n in range(1, 5)
    ]
    out.append(
        "  33 m, spotted in at least one of 1, 2, 3 or 4 photos from shifted spots: "
        + ", ".join(f"{c:.0%}" for c in chance)
    )
    text = "\n".join(out) + "\n"
    (HERE / "measure.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
