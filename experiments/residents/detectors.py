"""How often each version of the detector spots the real people counted in squares.py, in one photo.

    PYTHONPATH=src python -m experiments.residents.detectors shoot <published|countryside|final|overnight>
    PYTHONPATH=src python -m experiments.residents.detectors sheets   numbered cut-outs of every box, and their key
    python -m experiments.residents.detectors score                   prints the table and writes it to detectors.txt

Between sheets and score, a separate Claude Fable 5.2 session was given the folder of sheets, and nothing else, and
wrote checks/answers.json: person, not a person or cannot tell for each number. A box counts for a counted person when
it lies in or within 1 m of their cell. "Matched" cut-offs give every version 171 boxes on the whole map from 45 m.
"""

import math
import sys

import numpy as np
from PIL import Image, ImageDraw

from experiments.common import HEIGHTS, MAP, bare_map, centres_of, corners, shoot, window
from experiments.residents import squares

NAMES = ("published", "countryside", "final", "overnight")
MATCHED = {"published": 0.504, "countryside": 0.835, "final": 0.621, "overnight": 0.580}
OWN = {"countryside": 0.40, "final": 0.62, "overnight": 0.629}  # the cut-off chosen on each version's validation photos
KEEP = 0.30  # boxes are recorded from here up, below every cut-off
TILE, SIDE_M, PER = 300, 6.0, 16  # a cut-out in pixels and metres, and how many to a sheet


def inside(square, x, y) -> bool:
    return (
        square["x0"] - 1 <= x <= square["x0"] + squares.S + 1 and square["y0"] - 1 <= y <= square["y0"] + squares.S + 1
    )


def photograph(name: str) -> None:
    from experiments.detector_versions import version

    settings, bare = bare_map()
    eyes, boxes = version(name), {}
    for k, m in squares.load("counts.json", {}).items():
        boxes[k] = {}
        for h in HEIGHTS:
            frame = shoot(bare, settings, m["x0"] + squares.S / 2, m["y0"] + squares.S / 2, h)
            boxes[k][str(h)] = [
                [round(x, 2), round(y, 2), round(s, 3)]
                for x, y, s in centres_of(*eyes.boxes(frame.image), frame)
                if s >= KEEP and inside(m, x, y)
            ]
    squares.save(f"boxes/{name}.json", boxes)
    print(name, sum(len(found) for by in boxes.values() for found in by.values()), f"boxes at {KEEP} or more")


def draw_sheets(places: list[dict], folder) -> None:
    """Shuffled cut-outs with four yellow corners round 1.2 m in the middle, 16 to a sheet."""
    from lookout.simulator.bigmap import TiledGround

    ground = TiledGround(MAP)
    folder.mkdir(parents=True, exist_ok=True)
    for first in range(0, len(places), PER):
        sheet = Image.new("RGB", (4 * (TILE + 6), 4 * (TILE + 6)), "white")
        for j, p in enumerate(places[first : first + PER]):
            tile = Image.fromarray(window(ground, p["x"], p["y"], SIDE_M)).resize(
                (TILE, TILE), Image.Resampling.LANCZOS
            )
            draw = ImageDraw.Draw(tile)
            corners(draw, TILE / 2, TILE / 2, 0.6 / SIDE_M * TILE, 0.2 / SIDE_M * TILE)
            draw.rectangle((0, 0, 34, 18), fill=(0, 0, 0))
            draw.text((4, 3), str(p["n"]), fill=(255, 255, 255))
            sheet.paste(tile, ((j % 4) * (TILE + 6), (j // 4) * (TILE + 6)))
        sheet.save(folder / f"sheet-{first // PER + 1:02d}.jpg", quality=90)
    print(len(places), "places on", -(-len(places) // PER), "sheets")


def numbered(places: list[dict], seed: int) -> list[dict]:
    np.random.default_rng(seed).shuffle(places)
    return [dict(p, n=n + 1) for n, p in enumerate(places)]


def sheets() -> None:
    """Every place boxed at or above either cut-off by any version, places within 1 m taken as one."""
    places = []
    for name in NAMES:
        lowest = min(MATCHED[name], OWN.get(name, 1.0))
        for k, by in squares.load(f"boxes/{name}.json", {}).items():
            for x, y, score in (box for found in by.values() for box in found):
                if score >= lowest and not any(
                    p["square"] == k and math.dist((x, y), (p["x"], p["y"])) < 1.0 for p in places
                ):
                    places.append(dict(square=k, x=x, y=y))
    places = numbered(places, 20261222)
    squares.save("checks/key.json", places)
    draw_sheets(places, squares.HERE / "checks" / "sheets")


def answers(folder: str) -> list[tuple]:
    """(square, x, y, answer) for every place Fable has answered."""
    said = squares.load(f"{folder}/answers.json", {})
    return [
        (p["square"], p["x"], p["y"], said[str(p["n"])]["answer"])
        for p in squares.load(f"{folder}/key.json", [])
        if str(p["n"]) in said
    ]


def answer_at(truth: list[tuple], square: str, x: float, y: float) -> str | None:
    return next((a for k, px, py, a in truth if k == square and math.dist((x, y), (px, py)) < 1.0), None)


def tally(name: str, cut: float, means_person: tuple, truth: list[tuple]) -> dict:
    """For each height: the counted people spotted, as a set, and how many boxes were on things that are not people."""
    marked, boxes, out = squares.load("counts.json", {}), squares.load(f"boxes/{name}.json", {}), {}
    for h in map(str, HEIGHTS):
        spotted, wrong = set(), 0
        for k, m in marked.items():
            people = squares.counts(m)
            left = dict(people)
            for x, y, score in sorted(boxes[k][h], key=lambda b: -b[2]):
                said = answer_at(truth, k, x, y) if score >= cut else None
                wrong += said == "not a person"
                if said in means_person and (
                    cell := next((c for c in squares.cells_near(m, x, y) if left.get(c, 0) > 0), None)
                ):
                    spotted.add((k, cell, people[cell] - left[cell]))
                    left[cell] -= 1
        out[h] = (spotted, wrong)
    return out


def share(spotted: set) -> float:
    """Share of the counted people spotted, each square weighted by how many squares of its kind it stands for."""
    sizes, marked = squares.load("plan.json", {})["sizes"], squares.load("counts.json", {})
    done = {kind: sum(m["stratum"] == kind for m in marked.values()) for kind in sizes}
    weight = {k: sizes[m["stratum"]] / done[m["stratum"]] for k, m in marked.items()}
    return sum(weight[k] for k, _, _ in spotted) / sum(
        weight[k] * sum(squares.counts(m).values()) for k, m in marked.items()
    )


def report() -> str:
    from scipy.stats import binomtest

    marked, truth = squares.load("counts.json", {}), answers("checks")
    out = [
        f"{sum(sum(squares.counts(m).values()) for m in marked.values())} people counted in {len(marked)} squares. "
        "In one photo: share spotted (people), and boxes on things that are not people.",
        "p: sign test against the version that flies, on the people only one of the two spotted.",
    ]
    for title, means_person in (
        ("Boxes Fable called a person", ("person",)),
        ("Counting cannot tell as a person", ("person", "cannot tell")),
    ):
        out += ["", title]
        for kind, cuts in (("same number of boxes", MATCHED), ("own cut-off", OWN)):
            final = tally("final", cuts["final"], means_person, truth)
            for name in (n for n in NAMES if n in cuts):
                line = f"  {kind:21}{name:12}{cuts[name]:.3f}"
                for h, (spotted, wrong) in tally(name, cuts[name], means_person, truth).items():
                    mine, theirs = len(spotted - final[h][0]), len(final[h][0] - spotted)
                    p = f"p={binomtest(mine, mine + theirs).pvalue:.2f}" if mine + theirs else "      "
                    line += f"   {h} m {share(spotted):4.0%} ({len(spotted):2}) {wrong:3} wrong {p}"
                out.append(line.rstrip())
    return "\n".join(out) + "\n"


def score() -> None:
    text = report()
    (squares.HERE / "detectors.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    {"shoot": lambda: photograph(sys.argv[2]), "sheets": sheets, "score": score}[sys.argv[1]]()
