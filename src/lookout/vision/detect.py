"""Person detectors: anything that turns a Frame into scored boxes.

The trained detector is in detector.py. SimulatedDetector stands in for it
in tests and plain sweeps, where running a real model would be slow. It reads
the ground truth and misbehaves the way small-object detectors do: people a
few pixels tall are usually missed, people under canopy are harder,
person-sized decoys sometimes fire, and the background produces occasional
low-scoring false alarms. Its numbers say how well a strategy searches given a
detector like this; they say nothing about how good a real detector is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..simulator.scene import Scene, Target
from ..simulator.sim import Frame


@dataclass(frozen=True)
class Detection:
    px: float  # box centre in frame pixels
    py: float
    w: float  # box size in frame pixels
    h: float
    score: float  # 0–1 confidence
    label: str = "person"


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


def clothing(frame: Frame, x: float, y: float) -> str | None:
    """The one or two main colours of whatever is at a point on the ground,
    such as "orange and blue", so a find can be matched with a description."""
    px, py = frame.to_pixel(x, y)
    near = 1.1 / frame.gsd  # a person lying down reaches this far from their middle
    rows, columns = (slice(max(0, round(v - 2 * near)), round(v + 2 * near) + 1) for v in (py, px))
    patch = frame.image[rows, columns].astype(float)
    if not patch.size:
        return None
    away = np.hypot(np.arange(rows.start, rows.start + patch.shape[0])[:, None] + 0.5 - py,
                    np.arange(columns.start, columns.start + patch.shape[1])[None, :] + 0.5 - px)
    inside, around = away <= near, (away > near) & (away <= 2 * near)
    # the body is what does not look like the ground around it, and the middle counts for more
    ground = patch[around][:: max(1, int(around.sum()) // 200)]
    pixels, weight = patch[inside], np.exp(-((away[inside] / (0.7 * near)) ** 2))
    if len(ground):
        gap = np.sqrt(((pixels[:, None] - ground[None]) ** 2).sum(-1)).min(1)
        weight = weight * np.clip((gap - 8) / 25, 0, 1)
    names = colour_names(pixels)
    # trousers, hair and shade are dark on nearly everybody, so a bright colour says more
    amount = sorted(((float(weight[names == name].sum()) * (0.4 if name in ("black", "grey") else 1), name)
                     for name in set(names.tolist()) - {"skin"}), reverse=True)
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
    hue = 60 * np.select([top == red, top == green], [(green - blue) / safe % 6, 2 + (blue - red) / safe], 4 + (red - green) / safe)
    strong = spread / np.maximum(top, 1)  # 0 for grey, 1 for a pure colour
    earthy = (hue >= 10) & (hue < 48)
    return np.select(
        [top < 62, (strong < 0.2) & (top > 150), strong < 0.2, earthy & (strong < 0.62) & (top >= 135), earthy & (top < 150),
         (hue >= 180) & (hue < 260) & (top < 85), hue < 13, hue < 43, hue < 68, hue < 170, hue < 260, hue < 335],
        ["black", "white", "grey", "skin", "brown", "black", "red", "orange", "yellow", "green", "blue", "purple"], "red")


class SimulatedDetector:
    def __init__(
        self,
        scene: Scene,
        seed: int = 0,
        size50_px: float = 10.0,  # person size (longest side) detected half the time
        slope_px: float = 2.5,  # how sharply detection improves with size
        occluded_factor: float = 0.35,  # detection rate multiplier under canopy
        decoy_rate: float = 0.5,  # how often a clearly visible decoy fires
        clutter_per_frame: float = 0.2,  # mean background false alarms per photo
    ) -> None:
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.size50_px = size50_px
        self.slope_px = slope_px
        self.occluded_factor = occluded_factor
        self.decoy_rate = decoy_rate
        self.clutter_per_frame = clutter_per_frame

    def visibility(self, size_px: float) -> float:
        """Chance a fully visible person this many pixels long is detected."""
        return 1 / (1 + math.exp(-(size_px - self.size50_px) / self.slope_px))

    def detect(self, frame: Frame) -> list[Detection]:
        out = []
        for person in self.scene.persons:
            if not frame.contains(person.x, person.y):
                continue
            size_px = person.size / frame.gsd
            p = self.visibility(size_px) * (self.occluded_factor if person.occluded else 1.0)
            if self.rng.random() < p:
                score = self.rng.normal(0.45 + 0.45 * self.visibility(size_px) - 0.1 * person.occluded, 0.12)
                out.append(self._box(frame, person, score))
        for decoy in self.scene.decoys:
            if not frame.contains(decoy.x, decoy.y):
                continue
            if self.rng.random() < self.decoy_rate * self.visibility(decoy.size / frame.gsd):
                out.append(self._box(frame, decoy, self.rng.normal(0.42, 0.15)))
        for _ in range(self.rng.poisson(self.clutter_per_frame)):
            size = self.rng.uniform(5, 18)
            out.append(Detection(self.rng.uniform(0, frame.image.shape[1]), self.rng.uniform(0, frame.image.shape[0]),
                                 size, size, float(np.clip(self.rng.normal(0.28, 0.12), 0.01, 0.99))))
        return out

    def _box(self, frame: Frame, target: Target, score: float) -> Detection:
        px, py = frame.to_pixel(target.x, target.y)
        w, h = target.w / frame.gsd, target.h / frame.gsd
        jitter = max(0.5, 0.15 * max(w, h))  # localisation error grows with box size
        return Detection(px + self.rng.normal(0, jitter), py + self.rng.normal(0, jitter),
                         w, h, float(np.clip(score, 0.01, 0.99)))


class StubbornDetector(SimulatedDetector):
    """The same stand-in, but it repeats its mistakes: a rock that looks like a
    person in one photo looks like one in every photo, and someone who blends in
    keeps blending in. SimulatedDetector rolls fresh dice for each photo, which
    flatters any strategy that takes a second look. Real detectors fall between
    the two. Only background clutter stays random."""

    def __init__(self, scene: Scene, seed: int = 0, **kwargs) -> None:
        super().__init__(scene, seed, **kwargs)
        luck = np.random.default_rng([seed, 1])
        self._luck = {id(t): (luck.random(), luck.normal()) for t in [*scene.persons, *scene.decoys]}

    def detect(self, frame: Frame) -> list[Detection]:
        out = []
        for target, real in [(p, True) for p in self.scene.persons] + [(d, False) for d in self.scene.decoys]:
            if not frame.contains(target.x, target.y):
                continue
            chance, quality = self._luck[id(target)]
            seen = self.visibility(target.size / frame.gsd)
            if real:
                p = seen * (self.occluded_factor if target.occluded else 1.0)
                score = 0.45 + 0.45 * seen - 0.1 * target.occluded + 0.12 * quality
            else:
                p, score = self.decoy_rate * seen, 0.42 + 0.15 * quality
            if chance < p:
                out.append(self._box(frame, target, score))
        nobody = Scene(self.scene.name, self.scene.image, self.scene.gsd, [], [])
        here, self.scene = self.scene, nobody
        try:
            return out + super().detect(frame)  # with nobody there, only the clutter
        finally:
            self.scene = here
