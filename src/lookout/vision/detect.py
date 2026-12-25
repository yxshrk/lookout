"""Finding people in one photo: what every detector gives back, and the colours of what somebody is wearing.

The trained detector is in trained_detector.py. Its stand-in for tests and plain sweeps, which knows where everybody is,
belongs to the simulator (simulator/detector.py)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..aircraft import Frame
from .sight import Sight


@dataclass(frozen=True)
class Detection:
    px: float  # box centre in frame pixels
    py: float
    w: float  # box size in frame pixels
    h: float
    score: float  # 0–1 confidence
    label: str = "person"


class Detector:
    """Anything that finds people in a photo."""

    threshold = 0.0  # its cut-off: whatever scores at least this is taken for a person
    sight = Sight()  # the share of people it spots in one photo, which the search maths plans with

    def detect(self, frame: Frame, lowest: float | None = None) -> list[Detection]:
        """Everything in the photo that scores at least `lowest`, or at least its own cut-off if that is left out."""
        raise NotImplementedError


def clothing(frame: Frame, x: float, y: float) -> str | None:
    """The one or two main colours of whatever is at a point on the ground,
    such as "orange and blue", so a find can be matched with a description."""
    px, py = frame.to_pixel(x, y)
    near = 1.1 / frame.gsd  # a person lying down reaches this far from their middle
    rows, columns = (slice(max(0, round(v - 2 * near)), round(v + 2 * near) + 1) for v in (py, px))
    patch = frame.image[rows, columns].astype(float)
    if not patch.size:
        return None
    away = np.hypot(
        np.arange(rows.start, rows.start + patch.shape[0])[:, None] + 0.5 - py,
        np.arange(columns.start, columns.start + patch.shape[1])[None, :] + 0.5 - px,
    )
    inside, around = away <= near, (away > near) & (away <= 2 * near)
    # the body is what does not look like the ground around it, and the middle counts for more
    ground = patch[around][:: max(1, int(around.sum()) // 200)]
    pixels, weight = patch[inside], np.exp(-((away[inside] / (0.7 * near)) ** 2))
    if len(ground):
        gap = np.sqrt(((pixels[:, None] - ground[None]) ** 2).sum(-1)).min(1)
        weight = weight * np.clip((gap - 8) / 25, 0, 1)
    names = colour_names(pixels)
    # trousers, hair and shade are dark on nearly everybody, so a bright colour says more
    amount = sorted(
        (
            (float(weight[names == name].sum()) * (0.4 if name in ("black", "grey") else 1), name)
            for name in set(names.tolist()) - {"skin"}
        ),
        reverse=True,
    )
    if not amount or amount[0][0] == 0:
        return None
    (most, first), *others = amount
    second = next((name for share, name in others if share > 0.4 * most), None)
    return f"{first} and {second}" if second else first


def colour_names(pixels: np.ndarray) -> np.ndarray:
    """A plain name for each (red, green, blue) row."""
    red, green, blue = pixels.T
    top, spread = pixels.max(1), np.ptp(pixels, 1)
    safe = np.maximum(spread, 1e-6)
    hue = 60 * np.select(
        [top == red, top == green], [(green - blue) / safe % 6, 2 + (blue - red) / safe], 4 + (red - green) / safe
    )
    strong = spread / np.maximum(top, 1)  # 0 for grey, 1 for a pure colour
    earthy = (hue >= 10) & (hue < 48)
    return np.select(
        [
            top < 62,
            (strong < 0.2) & (top > 150),
            strong < 0.2,
            earthy & (strong < 0.62) & (top >= 135),
            earthy & (top < 150),
            (hue >= 180) & (hue < 260) & (top < 85),
            hue < 13,
            hue < 43,
            hue < 68,
            hue < 170,
            hue < 260,
            hue < 335,
        ],
        ["black", "white", "grey", "skin", "brown", "black", "red", "orange", "yellow", "green", "blue", "purple"],
        "red",
    )
