"""What the search knows so far: how many people are expected where.

The area is a grid. Each missing person, or group that is together, has a
layer of their own: how likely they are to be in each cell. With no target
they are spread over the whole area, more thickly where a person could be
standing than in open water. A target from a report moves part of them into
the place it names. Every photo uses up some of what is left, by its chance of
showing a person there.

This is Bayesian search (docs/theory.md): the value of a search is the chance that
someone is there times the chance of spotting them, and what was searched
without success becomes less worth searching again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import Box
from ..vision.scout import CLASSES, LIKELY
from ..vision.sight import Sight

STRENGTH = {"likely": 0.7, "possible": 0.4}  # how much of a person one report moves into the place it names
CLEARED_KEEPS = 0.1  # of what a place had, once a report says it is empty: reports can be wrong
# of a target's share, what goes to the part of the place it names; the rest stays, as a part can be wrong
PART_SHARE = 0.8
# What looking at the same ground again brings in all, next to one look. Measured from 33 m with the trained
# detector on 312 computer-made people (docs/design-log.md, section 17): one photo spots 21% of them, two from
# shifted positions 27%, three 30%, four 32%. Nothing is assumed beyond four; on real people it is not measured.
MORE_LOOKS = np.array([0.0, 1.0, 1.25, 1.39, 1.49])


@dataclass(frozen=True)
class Group:
    """One missing person, or several who are together, as the map needs them."""

    name: str
    how_many: float
    # (place, likely or possible, part or None), one for each report that says so
    targets: tuple[tuple[Box, str] | tuple[Box, str, Box | None], ...] = ()
    seen: float = 0.0  # the chance that the drone has already seen them: their best sighting
    any_ground: tuple[Box, ...] = ()  # of those places, the ones where the ground reading is not to be trusted


class SearchMap:
    def __init__(
        self,
        width_m: float,
        height_m: float,
        valid: np.ndarray | None = None,
        cell_m: float = 5.0,
        people: float = 1.0,
        sight: Sight = Sight(),
    ) -> None:
        """`valid` marks the ground that belongs to the search area, at any resolution; None means all of it.
        `people` is how many are missing, and `sight` what the detector looking for them can see."""
        self.width_m, self.height_m, self.sight = width_m, height_m, sight
        nx, ny = max(1, round(width_m / cell_m)), max(1, round(height_m / cell_m))
        self.shape = ny, nx
        # the middle of every column and every row of cells, in metres
        self.x, self.y = (np.arange(nx) + 0.5) * width_m / nx, (np.arange(ny) + 0.5) * height_m / ny
        self.ground = np.ones((ny, nx), bool)
        if valid is not None:
            rows = (self.y / height_m * valid.shape[0]).astype(int)
            columns = (self.x / width_m * valid.shape[1]).astype(int)
            self.ground = valid[np.ix_(rows, columns)]
            if not self.ground.any():
                raise ValueError("there is no ground to search")
        self.cover = np.full((ny, nx), -1, int)  # index into scout.CLASSES, -1 where nothing is known
        self.best = np.zeros((ny, nx))  # the best single look at each cell: its chance of spotting a person there
        self.looks = np.zeros((ny, nx), int)  # how many photos have shown each cell
        self.groups: list[Group] = [Group("others", people)]
        self.cleared: tuple[Box, ...] = ()
        self._layers: dict[str, np.ndarray] = {}
        self._weight: np.ndarray | None = None
        self._seen: np.ndarray | None = None
        self._sums: dict[float, np.ndarray] = {}  # for `gains`, until the map changes
        self._more: dict[float, np.ndarray] = {}  # for `more`, until the next photo

    def _changed(self) -> None:
        self._layers, self._weight, self._sums = {}, None, {}

    # ----------------------------------------------------------- what changes it

    def set_search(self, groups: list[Group], cleared: tuple[Box, ...] = ()) -> None:
        """Who is being looked for, where reports put them, and which places a report says are empty."""
        self.groups, self.cleared = list(groups), tuple(cleared)
        self._changed()

    def add_look(self, x: float, y: float, w: float, h: float, chance: float) -> None:
        """A photo was taken there. A second look at the same ground adds a little, as measured, and never as much
        as the first: whatever hid someone once will probably hide them again."""
        cells = self.cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        self.best[cells] = np.maximum(self.best[cells], chance)
        self.looks[cells] += 1
        self._seen, self._sums, self._more = None, {}, {}

    def add_credit(self, x: float, y: float, w: float, h: float, chance: float) -> None:
        """A photo already counted turns out to have had a better chance of showing people (the judge has answered
        for it): raise it, without counting another look."""
        cells = self.cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        self.best[cells] = np.maximum(self.best[cells], chance)
        self._seen, self._sums, self._more = None, {}, {}

    def add_cover(self, x: float, y: float, w: float, h: float, classes: np.ndarray) -> None:
        """What the high-altitude model made of a picture of that rectangle: a grid of class numbers."""
        rows, columns = self.cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        ys, xs = self.y[rows], self.x[columns]
        if not len(ys) or not len(xs):
            return
        high, wide = classes.shape
        half_y, half_x = self.height_m / self.shape[0] / 2, self.width_m / self.shape[1] / 2
        # of every cell, in the picture
        top, bottom = (_pixels(ys + half, y - h / 2, h, high) for half in (-half_y, half_y))
        left, right = (_pixels(xs + half, x - w / 2, w, wide) for half in (-half_x, half_x))
        counts = []
        for k in range(len(CLASSES)):  # the commonest class in each cell, from sums over rectangles
            total = np.pad((classes == k).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            counts.append(
                total[np.ix_(bottom, right)]
                - total[np.ix_(top, right)]
                - total[np.ix_(bottom, left)]
                + total[np.ix_(top, left)]
            )
        self.cover[rows, columns] = np.where(
            np.sum(counts, axis=0) > 0, np.argmax(counts, axis=0), self.cover[rows, columns]
        )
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

    # ----------------------------------------------------------- what it says

    def layer(self, name: str) -> np.ndarray:
        """Where one group might be: a share of them for every cell, adding up to 1."""
        if name not in self._layers:
            group = next(g for g in self.groups if g.name == name)
            base = self.ground * np.append(LIKELY, 1.0)[self.cover]  # the last entry is for cells nobody has classified
            doubt: dict[Box, float] = {}  # reports that agree about a place: their doubts multiply
            inside: dict[Box, list[tuple[float, Box | None]]] = {}  # and each says where in it, if anywhere
            for box, strength, *part in group.targets:
                doubt[box] = doubt.get(box, 1.0) * (1 - STRENGTH[strength])
                inside.setdefault(box, []).append((STRENGTH[strength], part[0] if part else None))
            # Places that differ cannot all be right, so each gets odds, and "somewhere else" always keeps 1 to 1.
            # Inside a place the kind of ground decides, unless the agent has reason not to trust the reading there,
            # and a part named by a report gets most of that report's share.
            places = [
                (
                    cells,
                    self._spread((self.ground if box in group.any_ground else base)[cells], cells, inside[box]),
                    (1 - left) / left,
                )
                for box, left in doubt.items()
                if base[cells := self.cells(*box)].sum() > 0
            ]
            whole = 1 + sum(odds for *_, odds in places)
            layer = base / base.sum() / whole
            for cells, spread, odds in places:
                layer[cells] += spread * odds / whole
            for box in self.cleared:
                layer[self.cells(*box)] *= CLEARED_KEEPS
            self._layers[name] = layer / layer.sum()
        return self._layers[name]

    def _spread(
        self, there: np.ndarray, cells: tuple[slice, slice], targets: list[tuple[float, Box | None]]
    ) -> np.ndarray:
        """How a place's share is laid out inside it, adding up to 1: each report that names it lays out its own
        part of it, in proportion to how strongly it says so."""
        whole = there / there.sum()
        total, out = sum(weight for weight, _ in targets), np.zeros(there.shape)
        for weight, part in targets:
            if part is None:
                out += weight / total * whole
                continue
            rows, columns = self.cells(*part)
            mine = np.zeros(there.shape, bool)
            mine[
                max(rows.start - cells[0].start, 0) : max(rows.stop - cells[0].start, 0),
                max(columns.start - cells[1].start, 0) : max(columns.stop - cells[1].start, 0),
            ] = True
            inner, outer = there * mine, there * ~mine
            if not inner.sum():
                laid = whole
            elif not outer.sum():
                laid = inner / inner.sum()
            else:
                laid = PART_SHARE * inner / inner.sum() + (1 - PART_SHARE) * outer / outer.sum()
            out += weight / total * laid
        return out

    def share(self, name: str, box: Box) -> float:
        """How much of one group the map puts inside a rectangle."""
        return float(self.layer(name)[self.cells(*box)].sum())

    @property
    def weight(self) -> np.ndarray:
        """People expected in each cell before any photo was taken."""
        if self._weight is None:
            self._weight = sum(
                (g.how_many * (1 - g.seen) * self.layer(g.name) for g in self.groups), np.zeros(self.shape)
            )
        return self._weight

    @property
    def seen(self) -> np.ndarray:
        """For every cell: the chance that a person there would have been spotted by now."""
        if self._seen is None:
            self._seen = chance_spotted(self.best, self.looks)
        return self._seen

    def more(self, chance: float) -> np.ndarray:
        """For every cell: what one more photo with that chance of spotting a person would add."""
        if chance not in self._more:
            after = chance_spotted(np.maximum(self.best, chance), self.looks + 1)
            self._more[chance] = np.maximum(after - self.seen, 0)
        return self._more[chance]

    def cells(self, x0: float, y0: float, x1: float, y1: float) -> tuple[slice, slice]:
        """The rows and columns of cells whose middle is in this rectangle."""
        return slice(*map(int, np.searchsorted(self.y, (y0, y1)))), slice(*map(int, np.searchsorted(self.x, (x0, x1))))

    def gains(self, centres: np.ndarray, w: float, h: float, chance: float) -> np.ndarray:
        """Finds to expect from one more photo at each (x, y) in `centres`."""
        if chance not in self._sums:  # sums of any rectangle from its four corners
            left = self.weight * self.more(chance)
            self._sums[chance] = np.pad(left.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        total = self._sums[chance]
        centres = np.asarray(centres, float).reshape(-1, 2)
        x0, x1 = (np.searchsorted(self.x, centres[:, 0] + side * w / 2) for side in (-1, 1))
        y0, y1 = (np.searchsorted(self.y, centres[:, 1] + side * h / 2) for side in (-1, 1))
        return total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]

    def added(self, centres: list[tuple[float, float]], w: float, h: float, chance: float) -> float:
        """Finds to expect from a whole set of photos, counting ground that two of them share only once."""
        xs, ys = zip(*centres)
        window = self.cells(min(xs) - w / 2, min(ys) - h / 2, max(xs) + w / 2, max(ys) + h / 2)
        shown = np.zeros([s.stop - s.start for s in window], bool)
        for x, y in centres:
            rows, columns = self.cells(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            shown[
                rows.start - window[0].start : rows.stop - window[0].start,
                columns.start - window[1].start : columns.stop - window[1].start,
            ] = True
        return float((self.weight[window] * self.more(chance)[window] * shown).sum())

    def summary(self, box: tuple[float, float, float, float]) -> dict:
        """One place in numbers: people expected, how well it has been searched, and what covers it."""
        cells = self.cells(*box)
        weight, ground, cover = self.weight[cells], self.ground[cells], self.cover[cells]
        known = cover[ground & (cover >= 0)]
        shares = {name: round(float((known == i).mean()), 2) for i, name in enumerate(CLASSES)} if known.size else {}
        return {
            "expected": float(weight.sum()),
            "cover": {k: v for k, v in shares.items() if v >= 0.05},
            "searched": float((weight * self.seen[cells]).sum() / weight.sum()) if weight.sum() else 1.0,
        }

    def photographed(self, box: Box) -> dict[str, tuple[int, int]]:
        """For each kind of ground in one place: how many cells there are, and how many a low photo has shown."""
        cells = self.cells(*box)
        ground, cover, shown = self.ground[cells], self.cover[cells], self.looks[cells] > 0
        kinds = {name: ground & (cover == i) for i, name in enumerate(CLASSES)}
        return {name: (int(kind.sum()), int((kind & shown).sum())) for name, kind in kinds.items() if kind.any()}

    def looks_at(self, x: float, y: float) -> int:
        """How many photos have shown this spot."""
        rows, columns = self.shape
        row, column = int(y / self.height_m * rows), int(x / self.width_m * columns)
        return int(self.looks[min(max(row, 0), rows - 1), min(max(column, 0), columns - 1)])

    def left(self, columns: int = 100) -> np.ndarray:
        """Where people are still expected, as a coarse picture of 0 to 1 for the page to draw."""
        step = max(1, math.ceil(self.shape[1] / columns))
        left = self.weight * (1 - self.seen)
        rows, cols = (math.ceil(n / step) for n in self.shape)
        padded = np.zeros((rows * step, cols * step))
        padded[: self.shape[0], : self.shape[1]] = left
        small = padded.reshape(rows, step, cols, step).mean((1, 3))
        return small / small.max() if small.max() > 0 else small


def chance_spotted(best: np.ndarray, looks: np.ndarray) -> np.ndarray:
    """The chance that somebody is spotted in at least one of this many looks, when the best of them had that chance.
    Never more than if every look were a fresh, independent try."""
    return np.minimum(best * MORE_LOOKS[np.minimum(looks, len(MORE_LOOKS) - 1)], 1 - (1 - best) ** looks)


def _pixels(at: np.ndarray, start: float, size: float, count: int) -> np.ndarray:
    """Which of `count` pixels, over `size` metres from `start`, each of these positions falls on."""
    return np.clip(((at - start) / size * count).round().astype(int), 0, count)
