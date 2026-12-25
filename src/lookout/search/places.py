"""The named places on the team's map, and what ground a name stands for.

A name can be a place, a part of a place ("barn, west") or the strip of ground beside one ("north of barn"). The drone
and the agent speak of ground only by such names.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from ..geometry import Box, area, distance_to

SIDES = {"north of": (0, -1), "east of": (1, 0), "south of": (0, 1), "west of": (-1, 0)}
NEXT_TO = (60.0, 120.0)  # metres; how far "north of" a place reaches: as far as the place is deep, within these
COMPASS = (("north-west", "north", "north-east"), ("west", "middle", "east"), ("south-west", "south", "south-east"))
PARTS = tuple(part for row in COMPASS for part in row)
PART_M = (75.0, 60.0)  # a place is cut into parts of about this width and height, at most three by three


def side_of(name: str) -> str | None:
    """Which side of a place this ground is on, such as "north of"; None for a place itself."""
    return next((side for side in SIDES if name.startswith(f"{side} ")), None)


def base_of(name: str) -> str:
    """The place a strip of ground beside it belongs to: "north of barn" is barn's."""
    side = side_of(name)
    return name[len(side) + 1 :] if side else name


def place_names(names: Iterable[str]) -> Callable[[str], str | None]:
    """A check for place names: the name as the map spells it, or None. The ground beside a place counts,
    and so do small slips such as capitals or a "the" in front."""
    known = {_plain(name): name for name in names}

    def proper(text: str) -> str | None:
        plain = _plain(text)
        if plain in known:
            return known[plain]
        for side in SIDES:
            if plain.startswith(side + " ") and (inner := known.get(_plain(plain[len(side) :]))):
                return f"{side} {inner}"
        return None

    return proper


def _plain(text: str) -> str:
    return re.sub(r"^(in |on |at )?(the )?", "", " ".join(text.lower().split()))


class Places:
    def __init__(self, width_m: float, height_m: float) -> None:
        self.width_m, self.height_m = width_m, height_m
        self.named: dict[str, Box] = {}  # the places on the team's map
        # those, the strips beside them that have been named so far, and all their parts
        self.boxes: dict[str, Box] = {}
        self.parts: dict[str, dict[str, Box]] = {}  # a place or a strip -> its parts, by their compass names

    def add(self, name: str, box: Box) -> None:
        """Put a place on the map."""
        self.named[name] = box
        self._add_with_parts(name, box)

    def _add_with_parts(self, name: str, box: Box) -> None:
        self.boxes[name] = box
        x0, y0, x1, y1 = box
        columns, rows = (min(3, max(1, round(size / part))) for size, part in zip((x1 - x0, y1 - y0), PART_M))
        self.parts[name] = {}
        if columns * rows == 1:
            return
        across, down = ({1: (1,), 2: (0, 2), 3: (0, 1, 2)}[n] for n in (columns, rows))
        for j, row in enumerate(down):
            for i, column in enumerate(across):
                part = (
                    x0 + (x1 - x0) * i / columns,
                    y0 + (y1 - y0) * j / rows,
                    x0 + (x1 - x0) * (i + 1) / columns,
                    y0 + (y1 - y0) * (j + 1) / rows,
                )
                self.parts[name][COMPASS[row][column]] = self.boxes[f"{name}, {COMPASS[row][column]}"] = part

    # ----------------------------------------------------------- from a name to its ground

    def proper(self, text: str) -> str | None:
        """A place name as the map spells it, if the map has that ground."""
        name = place_names(self.named)(text)
        return name if name and self.find(name) else None

    def find(self, name: str) -> Box | None:
        """The ground a name stands for, or None if the map has no such ground. The strip beside a place goes on the map
        when it is first named."""
        if name not in self.boxes and (strip := self._beside(name)):
            self._add_with_parts(name, strip)
        return self.boxes.get(name)

    def box(self, name: str) -> Box:
        """The ground of a place that is on the map, as every place in the case file is."""
        return self.boxes[name]

    def _beside(self, name: str) -> Box | None:
        side = side_of(name)
        around = self.boxes.get(base_of(name)) if side and not side_of(base_of(name)) else None
        if around is None:
            return None
        (x0, y0, x1, y1), (right, down) = around, SIDES[side]
        deep = min(max(x1 - x0 if right else y1 - y0, NEXT_TO[0]), NEXT_TO[1])
        # beside a small thing is more than its own width
        wider = max(NEXT_TO[0] - (y1 - y0 if right else x1 - x0), 0) / 2
        if right:
            x0, x1, y0, y1 = *((x1, x1 + deep) if right > 0 else (x0 - deep, x0)), y0 - wider, y1 + wider
        else:
            y0, y1, x0, x1 = *((y1, y1 + deep) if down > 0 else (y0 - deep, y0)), x0 - wider, x1 + wider
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.width_m), min(y1, self.height_m)
        return (x0, y0, x1, y1) if x1 - x0 > 5 and y1 - y0 > 5 else None

    def parts_of(self, place: str) -> tuple[str, ...]:
        """The parts of a place the agent can name, as callers speak: a side ("north") is every cell along that edge,
        and a corner ("north-west") or the middle is one cell. A long thin place has only west, middle and east. A
        place small enough to be searched whole has no parts."""
        cells = self.parts[place]
        if not any("-" in cell for cell in cells):  # cut one way only: west, middle and east, in that order
            return tuple(cells)
        sides = [side for side in ("north", "south", "east", "west") if any(side in cell.split("-") for cell in cells)]
        return tuple(sides + [cell for cell in cells if cell not in sides and (cell == "middle" or "-" in cell)])

    def part_box(self, place: str, part: str | None) -> Box | None:
        """The ground a part stands for: one cell, or the cells along a side together."""
        cells = self.parts[place]
        boxes = [box for cell, box in cells.items() if part == cell or (part and part in cell.split("-"))]
        if not part or not boxes or (part == "middle" and part not in cells):
            return None
        return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)

    # ----------------------------------------------------------- from a point to a name

    def nearest(self, x: float, y: float) -> str:
        """The named place a point is in, or the nearest one. The smallest, if it is in several."""
        return min(self.named, key=lambda n: (distance_to(self.named[n], x, y), area(self.named[n])), default="")

    def where(self, x: float, y: float) -> str:
        """The same in words: "in barn", or "40 m from barn"."""
        name = self.nearest(x, y)
        if not name:
            return ""
        away = distance_to(self.named[name], x, y)
        return f"in {name}" if away == 0 else f"{away:.0f} m from {name}"
