"""What the search knows so far: how many people are expected where.

The area is a grid. Each cell holds the number of missing people expected
there. Everyone starts spread over the whole area, more thickly where a person
could be standing than in open water. A clue from a field report moves part of
a person into the place it names, or thins a place out. Every photo uses up
some of what is left, by its chance of showing a person there.

This is classic search theory: the value of a search is the chance that
someone is there times the chance of spotting them, and what was searched
without success becomes less worth searching again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scout import CLASSES, LIKELY

# The simulated detector's chance of spotting a person, by how many pixels long they are.
HALF_SPOTTED_PX, SLOPE_PX = 10.0, 2.5
PERSON_SIZES_M = (1.7, 0.9, 0.6)  # lying, sitting, standing, seen from above

TRUST = {"low": 0.15, "medium": 0.4, "high": 0.7}  # how much of a person a clue moves, or how far it thins a place out


def spotting_chance(metres_per_px: float) -> float:
    return sum(1 / (1 + math.exp(-(size / metres_per_px - HALF_SPOTTED_PX) / SLOPE_PX))
               for size in PERSON_SIZES_M) / len(PERSON_SIZES_M)


@dataclass(frozen=True)
class Sight:
    """What a person detector can see. The default fits the simulated detector; a trained one needs measuring."""

    sees: tuple[tuple[float, float], ...] = ()  # (metres per pixel, share of people spotted in one photo), sharpest first

    def chance(self, metres_per_px: float) -> float:
        if not self.sees:
            return spotting_chance(metres_per_px)
        sizes, shares = zip(*self.sees)
        blurrier = max(metres_per_px / sizes[-1], 1.0)  # past the last measurement a person just covers fewer pixels
        return float(np.interp(metres_per_px, sizes, shares)) / blurrier**2


@dataclass(frozen=True)
class Clue:
    """What one report says about one place."""

    report: int
    place: str
    box: tuple[float, float, float, float]
    likely: bool
    trust: str  # low, medium or high


class SearchMap:
    def __init__(self, width_m: float, height_m: float, valid: np.ndarray | None = None, cell_m: float = 5.0,
                 people: float = 1.0, sight: Sight = Sight()) -> None:
        """`valid` marks the ground that belongs to the search area, at any resolution; None means all of it.
        `people` is how many are missing, and `sight` what the detector looking for them can see."""
        self.width_m, self.height_m, self.people, self.sight = width_m, height_m, people, sight
        nx, ny = max(1, round(width_m / cell_m)), max(1, round(height_m / cell_m))
        self.shape = ny, nx
        self._x, self._y = (np.arange(nx) + 0.5) * width_m / nx, (np.arange(ny) + 0.5) * height_m / ny
        self.ground = np.ones((ny, nx), bool)
        if valid is not None:
            rows = (self._y / height_m * valid.shape[0]).astype(int)
            columns = (self._x / width_m * valid.shape[1]).astype(int)
            self.ground = valid[np.ix_(rows, columns)]
            if not self.ground.any():
                raise ValueError("there is no ground to search")
        self.cover = np.full((ny, nx), -1, int)  # index into scout.CLASSES, -1 where nothing is known
        self.seen = np.zeros((ny, nx))
        self.clues: list[Clue] = []
        self.settled: set[tuple[int, str]] = set()  # clues whose person has been found, as (report, place)
        self.found = 0
        self._weight: np.ndarray | None = None
        self._sums: dict[float, np.ndarray] = {}  # for `gains`, until the map changes

    def _changed(self) -> None:
        self._weight, self._sums = None, {}

    # ----------------------------------------------------------- what changes it

    def add_clue(self, clue: Clue) -> None:
        self.clues = [c for c in self.clues if (c.report, c.place) != (clue.report, clue.place)] + [clue]
        self.settled.discard((clue.report, clue.place))
        self._changed()

    def drop_report(self, report: int) -> int:
        """Forget every clue from a report that turned out to be wrong, or that is settled. Returns how many."""
        kept = [c for c in self.clues if c.report != report]
        gone = len(self.clues) - len(kept)
        self.clues = kept
        self._changed()
        return gone

    def add_look(self, x: float, y: float, w: float, h: float, chance: float) -> None:
        """A photo was taken there. The best look counts, not the number of looks: whatever hid someone once
        will probably hide them again."""
        cells = self._cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        self.seen[cells] = np.maximum(self.seen[cells], chance)
        self._sums = {}

    def add_cover(self, x: float, y: float, w: float, h: float, classes: np.ndarray) -> None:
        """What the high-altitude model made of a picture of that rectangle: a grid of class numbers."""
        rows, columns = self._cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        ys, xs = self._y[rows], self._x[columns]
        if not len(ys) or not len(xs):
            return
        high, wide = classes.shape
        half_y, half_x = self.height_m / self.shape[0] / 2, self.width_m / self.shape[1] / 2
        counts = []
        for k in range(len(CLASSES)):  # the commonest class in each cell, from sums over rectangles
            total = np.pad((classes == k).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            edge = lambda v, size, start, n: np.clip(((v - start) / size * n).round().astype(int), 0, n)  # noqa: E731
            a, b = edge(ys - half_y, h, y - h / 2, high), edge(ys + half_y, h, y - h / 2, high)
            c, d = edge(xs - half_x, w, x - w / 2, wide), edge(xs + half_x, w, x - w / 2, wide)
            counts.append(total[np.ix_(b, d)] - total[np.ix_(a, d)] - total[np.ix_(b, c)] + total[np.ix_(a, c)])
        self.cover[rows, columns] = np.where(np.sum(counts, axis=0) > 0, np.argmax(counts, axis=0), self.cover[rows, columns])
        self._changed()

    def on_map(self, x: float, y: float, w: float, h: float, shape: tuple[int, int]) -> np.ndarray:
        """For a picture of that rectangle, cut into a grid of `shape`: which parts show ground of the search area."""
        high, wide = shape
        rows = ((y - h / 2 + (np.arange(high) + 0.5) / high * h) / self.height_m * self.shape[0]).astype(int)
        columns = ((x - w / 2 + (np.arange(wide) + 0.5) / wide * w) / self.width_m * self.shape[1]).astype(int)
        there = np.ix_((rows >= 0) & (rows < self.shape[0]), (columns >= 0) & (columns < self.shape[1]))
        out = np.zeros(shape, bool)
        out[there] = self.ground[np.ix_(rows[there[0].ravel()], columns[there[1].ravel()])]
        return out

    def add_find(self, x: float, y: float) -> None:
        """One person fewer to look for. What sent the drone to that place is settled, or it would stay there for ever."""
        self.found += 1
        here = [c for c in self.clues if c.likely and c.box[0] <= x <= c.box[2] and c.box[1] <= y <= c.box[3]]
        if here:
            size = min((c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) for c in here)
            self.settled |= {(c.report, c.place) for c in here if (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) == size}
        self._changed()

    # ----------------------------------------------------------- what it says

    @property
    def weight(self) -> np.ndarray:
        """People expected in each cell before any photo was taken."""
        if self._weight is None:
            base = self.ground * np.append(LIKELY, 1.0)[self.cover]  # the last entry is for cells nobody has classified
            moved = np.zeros(self.shape)
            doubt: dict[tuple, float] = {}  # reports that agree about a place are about the same person
            for clue in self.clues:
                if clue.likely and (clue.report, clue.place) not in self.settled:
                    doubt[clue.box] = doubt.get(clue.box, 1.0) * (1 - TRUST[clue.trust])
            for box, left in doubt.items():
                cells = self._cells(*box)
                there = base[cells]
                if there.sum() > 0:
                    moved[cells] += (1 - left) * there / there.sum()
            everywhere = base / base.sum() if base.sum() else base
            missing = max(self.people - self.found, 0.2)
            weight = everywhere * max(missing - moved.sum(), 0.3 * missing) + moved
            for clue in self.clues:
                if not clue.likely:
                    weight[self._cells(*clue.box)] *= 1 - TRUST[clue.trust]
            self._weight = weight
        return self._weight

    def _cells(self, x0: float, y0: float, x1: float, y1: float) -> tuple[slice, slice]:
        return slice(*map(int, np.searchsorted(self._y, (y0, y1)))), slice(*map(int, np.searchsorted(self._x, (x0, x1))))

    def gains(self, centres: np.ndarray, w: float, h: float, chance: float) -> np.ndarray:
        """Finds to expect from one more photo at each (x, y) in `centres`."""
        if chance not in self._sums:  # sums of any rectangle from its four corners
            left = self.weight * np.maximum(chance - self.seen, 0)
            self._sums[chance] = np.pad(left.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        total = self._sums[chance]
        centres = np.asarray(centres, float).reshape(-1, 2)
        x0, x1 = (np.searchsorted(self._x, centres[:, 0] + side * w / 2) for side in (-1, 1))
        y0, y1 = (np.searchsorted(self._y, centres[:, 1] + side * h / 2) for side in (-1, 1))
        return total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]

    def gain(self, x: float, y: float, w: float, h: float, chance: float) -> float:
        return float(self.gains([(x, y)], w, h, chance)[0])

    def added(self, centres: list[tuple[float, float]], w: float, h: float, chance: float) -> float:
        """Finds to expect from a whole set of photos, counting ground that two of them share only once."""
        xs, ys = zip(*centres)
        window = self._cells(min(xs) - w / 2, min(ys) - h / 2, max(xs) + w / 2, max(ys) + h / 2)
        shown = np.zeros([s.stop - s.start for s in window], bool)
        for x, y in centres:
            rows, columns = self._cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            shown[rows.start - window[0].start:rows.stop - window[0].start,
                  columns.start - window[1].start:columns.stop - window[1].start] = True
        return float((self.weight[window] * np.maximum(chance - self.seen[window], 0) * shown).sum())

    @property
    def searched(self) -> float:
        """Share of the missing people who would have been spotted by now, if the map is right."""
        return float((self.weight * self.seen).sum() / self.weight.sum())

    def summary(self, box: tuple[float, float, float, float]) -> dict:
        """One place in numbers: people expected, how well it has been searched, and what covers it."""
        cells = self._cells(*box)
        weight, ground, cover = self.weight[cells], self.ground[cells], self.cover[cells]
        known = cover[ground & (cover >= 0)]
        shares = {name: round(float((known == i).mean()), 2) for i, name in enumerate(CLASSES)} if known.size else {}
        return {"expected": float(weight.sum()), "cover": {k: v for k, v in shares.items() if v >= 0.05},
                "searched": float((weight * self.seen[cells]).sum() / weight.sum()) if weight.sum() else 1.0}

    def cover_at(self, x: float, y: float) -> str | None:
        row, column = (min(int(v / size * n), n - 1) for v, size, n in
                       ((y, self.height_m, self.shape[0]), (x, self.width_m, self.shape[1])))
        return CLASSES[self.cover[row, column]] if self.cover[row, column] >= 0 else None

    def left(self, columns: int = 100) -> np.ndarray:
        """Where people are still expected, as a coarse picture of 0 to 1 for the page to draw."""
        step = max(1, math.ceil(self.shape[1] / columns))
        left = self.weight * (1 - self.seen)
        rows, cols = (math.ceil(n / step) for n in self.shape)
        padded = np.zeros((rows * step, cols * step))
        padded[:self.shape[0], :self.shape[1]] = left
        small = padded.reshape(rows, step, cols, step).mean((1, 3))
        return small / small.max() if small.max() > 0 else small
