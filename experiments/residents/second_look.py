"""What the second look adds on the real people counted in squares.py: the detector's half-sure spots (0.20 to 0.62),
cut out and judged by Claude Sonnet 5.5 exactly as in flight (src/lookout/vision/judge.py).

    PYTHONPATH=src python -m experiments.residents.second_look shoot    photos, spots and the judge's sheets
    PYTHONPATH=src python -m experiments.residents.second_look judge    asks Claude, about $0.12
    PYTHONPATH=src python -m experiments.residents.second_look sheets   the places not checked in detectors.py yet
    python -m experiments.residents.second_look score                   prints the table, writes second_look.txt

The key is again a separate Claude Fable 5.2 session (checks-band/answers.json) that did not see Sonnet's answers.
The rates the drone plans with (models.toml) are the 0.20 row that count "cannot tell" as a person.
"""

import math
import sys
from dataclasses import dataclass, field

import numpy as np

from experiments.common import DETECTOR, HEIGHTS, bare_map, shoot
from experiments.residents import squares
from experiments.residents.detectors import answer_at, answers, draw_sheets, inside, numbered, share

FLOOR, HIGH, SAME = 0.20, 0.62, 3.0  # as in flight: a spot within 3 m of a surer one is not asked about
FLOORS = (0.20, 0.30, 0.40)
SHEETS = squares.HERE / "band" / "judge-sheets"


def photograph() -> None:
    from lookout.vision.judge import Spot, sheet
    from lookout.vision.trained_detector import TrainedDetector

    settings, bare = bare_map()
    eyes, photos = TrainedDetector(DETECTOR, 0.10), {}
    SHEETS.mkdir(parents=True, exist_ok=True)
    for k, m in squares.load("counts.json", {}).items():
        for h in HEIGHTS:
            frame = shoot(bare, settings, m["x0"] + squares.S / 2, m["y0"] + squares.S / 2, h)
            boxes, scores = eyes.boxes(frame.image)
            middles = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4)]
            world = [frame.to_world(*c) for c in middles]
            sure = [(*w, float(q)) for w, q in zip(world, scores) if q >= HIGH]
            spots = [
                Spot(*c, float(q))
                for c, w, q in zip(middles, world, scores)
                if FLOOR <= q < HIGH and not any(math.dist(w, v[:2]) < SAME for v in sure)
            ]
            row = {
                "sure": [[round(float(x), 2), round(float(y), 2), round(q, 3)] for x, y, q in sure if inside(m, x, y)],
                "chosen": [],
            }
            if any(inside(m, *frame.to_world(s.x, s.y)) for s in spots):
                picture, chosen = sheet(frame.image, frame.gsd, spots)
                picture.save(SHEETS / f"{k}-{h}.jpg", quality=92)
                for s in chosen:
                    x, y = frame.to_world(s.x, s.y)
                    row["chosen"].append([round(float(x), 2), round(float(y), 2), round(s.score, 3), inside(m, x, y)])
            photos[f"{k}-{h}"] = row
    squares.save("band/photos.json", photos)
    print(len(photos), "photos,", sum(bool(p["chosen"]) for p in photos.values()), "with a half-sure spot in a square")


def judge() -> None:
    from PIL import Image

    from lookout.vision.judge import ClaudeJudge, JudgeFailed

    claude, said = ClaudeJudge(), squares.load("band/judge.json", {})
    for name, photo in squares.load("band/photos.json", {}).items():
        if photo["chosen"] and name not in said:
            try:
                said[name] = claude.judge(Image.open(SHEETS / f"{name}.jpg"), len(photo["chosen"]))
            except JudgeFailed as error:
                print(name, "failed:", error)
                continue
            squares.save("band/judge.json", said)
    print(len(said), "sheets judged")


def half_sure() -> list[tuple]:
    """(square, height, x, y, score, Sonnet's answer) for every half-sure spot inside a square."""
    said = squares.load("band/judge.json", {})
    return [
        (*name.split("-"), x, y, score, answer)
        for name, photo in squares.load("band/photos.json", {}).items()
        if photo["chosen"]
        for (x, y, score, within), answer in zip(photo["chosen"], said[name])
        if within
    ]


def sheets() -> None:
    truth, places = answers("checks"), []
    for k, _, x, y, _, _ in half_sure():
        if answer_at(truth, k, x, y) is None and not any(
            p["square"] == k and math.dist((x, y), (p["x"], p["y"])) < 1.0 for p in places
        ):
            places.append(dict(square=k, x=x, y=y))
    places = numbered(places, 20261223)
    squares.save("checks-band/key.json", places)
    draw_sheets(places, squares.HERE / "checks-band" / "sheets")


class Square:
    """A square with the people Fable counted in it, each of whom can be spotted once."""

    def __init__(self, name: str, marks: dict) -> None:
        self.name, self.marks, self.people = name, marks, squares.counts(marks)
        self.left = dict(self.people)  # cell -> how many of them have not been spotted yet

    def take(self, x: float, y: float) -> tuple | None:
        """The counted person a spot is on, if one there has not been spotted yet."""
        cell = next((c for c in squares.cells_near(self.marks, x, y) if self.left.get(c, 0) > 0), None)
        if cell is None:
            return None
        self.left[cell] -= 1
        return self.name, cell, self.people[cell] - self.left[cell] - 1


@dataclass
class Tally:
    """What the second look does with the photos from one height."""

    alone: set = field(default_factory=set)  # people the detector spots by itself
    added: set = field(default_factory=set)  # and those the second look adds
    on_people: int = 0  # half-sure spots on people
    kept: int = 0  # those of them that Sonnet called a person
    others: int = 0  # half-sure spots on other things
    passed: int = 0  # those of them that it called a person

    def count(self, square: Square, sure: list, half: list[tuple], truth: list, means_person: tuple[str, ...]) -> None:
        for x, y, _ in sorted(sure, key=lambda spot: -spot[2]):
            if answer_at(truth, square.name, x, y) in means_person and (person := square.take(x, y)):
                self.alone.add(person)
        for _, _, x, y, _, said in sorted(half, key=lambda spot: -spot[4]):
            true, called_person = answer_at(truth, square.name, x, y), said == "person"
            if true == "not a person":
                self.others += 1
                self.passed += called_person
            if true in means_person:
                self.on_people += 1
                self.kept += called_person
                person = square.take(x, y)
                if person and called_person:
                    self.added.add(person)

    def __str__(self) -> str:
        return (
            f"{share(self.alone):3.0%} -> {share(self.alone | self.added):3.0%}, "
            f"kept {self.kept:2} of {self.on_people:<2} passed {self.passed} of {self.others:<2}"
        )


def report() -> str:
    marked, photos = squares.load("counts.json", {}), squares.load("band/photos.json", {})
    truth, spots = answers("checks") + answers("checks-band"), half_sure()
    out = [
        f"{len(spots)} half-sure spots in the counted squares. Spotted in one photo: by the detector alone -> with the "
        "second look.",
        "Kept: spots on people that Sonnet called a person. Passed: spots on other things that it called a person.",
    ]
    for title, means_person in (
        ("Places Fable called a person", ("person",)),
        ("Counting cannot tell as a person", ("person", "cannot tell")),
    ):
        out += ["", title]
        for floor in FLOORS:
            line = f"  from {floor:.2f}"
            for height in map(str, HEIGHTS):
                tally = Tally()
                for name, marks in marked.items():
                    half = [spot for spot in spots if spot[:2] == (name, height) and spot[4] >= floor]
                    tally.count(Square(name, marks), photos[f"{name}-{height}"]["sure"], half, truth, means_person)
                line += f"   {height} m {tally}"
            out.append(line.rstrip())
    return "\n".join(out) + "\n"


def score() -> None:
    text = report()
    (squares.HERE / "second_look.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    {"shoot": photograph, "judge": judge, "sheets": sheets, "score": score}[sys.argv[1]]()
