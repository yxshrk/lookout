"""How well a detector spots people, by how much ground one pixel covers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# The simulated detector's chance of spotting a person, by how many pixels long they are.
HALF_SPOTTED_PX, SLOPE_PX = 10.0, 2.5

PERSON_SIZES_M = (1.7, 0.9, 0.6)  # lying, sitting, standing, seen from above


def spotting_chance(metres_per_px: float) -> float:
    return sum(
        1 / (1 + math.exp(-(size / metres_per_px - HALF_SPOTTED_PX) / SLOPE_PX)) for size in PERSON_SIZES_M
    ) / len(PERSON_SIZES_M)


@dataclass(frozen=True)
class Sight:
    """What a person detector can see. The default fits the simulated detector; a trained one needs measuring."""

    # (metres per pixel, share of people spotted in one photo), sharpest first
    sees: tuple[tuple[float, float], ...] = ()

    def chance(self, metres_per_px: float) -> float:
        if not self.sees:
            return spotting_chance(metres_per_px)
        sizes, shares = zip(*self.sees)
        blurrier = max(metres_per_px / sizes[-1], 1.0)  # past the last measurement a person just covers fewer pixels
        return float(np.interp(metres_per_px, sizes, shares)) / blurrier**2
