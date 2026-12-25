"""The high-altitude model: what covers the ground.

From high up a person is a handful of pixels, so this model does not look for
people. It says what it is looking at: water, buildings, trees or dry ground.
That tells the search where a person could be at all, and tells the agent
whether a faint sighting is on a roof or in the middle of a flooded street.

It runs on the satellite picture before take-off and on every wide photo in
flight. Any model with an `analyse` method fits. `ColourScout` is the starting
point: hand-written rules on colour and texture, nothing learned. The trained
model is in ground.py.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

CLASSES = ("water", "buildings", "trees", "dry ground")
LIKELY = np.array([0.15, 1.0, 0.4, 1.0])  # how likely a stranded person is to be seen on each, per square metre
UNKNOWN = 255  # in a grid of class numbers: the picture does not show the search area there
WORK_GSD = 0.6  # metres per pixel the rules work at


class Scout(Protocol):
    def analyse(self, image: np.ndarray, gsd: float) -> np.ndarray:
        """A grid of class numbers (indexes into CLASSES) covering the whole image."""


class ColourScout:
    """Flood water is smooth and dull, plants are green, bare soil is brown, and the rest is taken to be built."""

    def analyse(self, image: np.ndarray, gsd: float) -> np.ndarray:
        height, width = image.shape[:2]
        scale = min(1.0, gsd / WORK_GSD)
        size = max(8, round(width * scale)), max(8, round(height * scale))
        rgb = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX), np.float32)
        red, green, blue = np.moveaxis(rgb, 2, 0)
        light = rgb.mean(2)
        rough = np.sqrt(np.maximum(_blur(light**2) - _blur(light) ** 2, 0))
        out = np.full(light.shape, CLASSES.index("buildings"), np.uint8)
        plants = (2 * green - red - blue > 10) & (green > blue + 8) & (green >= red - 4)
        colour = rgb.max(2) - rgb.min(2)
        water = ~plants & (rough < 9) & (light > 25) & (light < 152) & (colour < 62)
        soil = ~plants & ~water & (red - blue > 26) & (red - blue < 75) & (light > 105) & (light < 190) & (rough < 22)
        out[plants], out[water], out[soil] = (CLASSES.index(c) for c in ("trees", "water", "dry ground"))
        return _majority(out)


class ByDetail:
    """One model for sharp pictures, another for those blurrier than `limit` metres per pixel, such as satellite
    ones."""

    def __init__(self, sharp: Scout, blurry: Scout, limit: float) -> None:
        self.sharp, self.blurry, self.limit = sharp, blurry, limit

    def analyse(self, image: np.ndarray, gsd: float) -> np.ndarray:
        return (self.sharp if gsd <= self.limit else self.blurry).analyse(image, gsd)


def _blur(values: np.ndarray, radius: int = 2) -> np.ndarray:
    """Mean over a (2 * radius + 1) square around each pixel."""
    size = 2 * radius + 1
    total = np.pad(np.pad(values.astype(np.float64), radius, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]) / size**2


def _majority(classes: np.ndarray) -> np.ndarray:
    """Replace each pixel with the commonest class around it, which removes specks."""
    return np.argmax([_blur(classes == k) for k in range(len(CLASSES))], axis=0).astype(np.uint8)
