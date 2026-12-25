"""Points and rectangles on the ground, in metres: x to the east, y to the south, from the map's north-west corner."""

from __future__ import annotations

import math

import numpy as np

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def centre(box: Box) -> Point:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def inside(box: Box, x: float, y: float) -> bool:
    """Whether a point is in a box, its edge included."""
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def around(x: float, y: float, width: float, height: float) -> Box:
    """The box of that size with the point in its middle."""
    return x - width / 2, y - height / 2, x + width / 2, y + height / 2


def distance_to(box: Box, x: float, y: float) -> float:
    """Metres from a point to the nearest edge of a box; 0 inside it."""
    return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))


def area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def crosses(a: Point, b: Point, box: Box) -> bool:
    """Whether the straight line from a to b passes through the inside of a box."""
    enter, leave = 0.0, 1.0
    for start, change, low, high in ((a[0], b[0] - a[0], box[0], box[2]), (a[1], b[1] - a[1], box[1], box[3])):
        if abs(change) < 1e-9:
            if not low < start < high:
                return False
        else:
            near, far = sorted(((low - start) / change, (high - start) / change))
            enter, leave = max(enter, near), min(leave, far)
    return leave - enter > 1e-9


def lawnmower(width_m: float, height_m: float, footprint: tuple[float, float], overlap: float) -> list[Point]:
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
