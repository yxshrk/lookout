"""Stand-ins for the trained detector in tests and plain sweeps, where running a real model would be slow.

They read the ground truth and misbehave the way small-object detectors do: people a few pixels tall are usually missed,
people under canopy are harder, person-sized decoys sometimes fire, and the background produces occasional low-scoring
false alarms. Their numbers say how well a search does given a detector like this; they say nothing about how good a
real detector is.
"""

from __future__ import annotations

import math

import numpy as np

from ..aircraft import Frame
from ..vision.detect import Detection, Detector
from .scene import Placed, Scene


class SimulatedDetector(Detector):
    """Rolls fresh dice for each photo. It has no cut-off: every score it gives is given."""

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

    def detect(self, frame: Frame, lowest: float | None = None) -> list[Detection]:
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
        return out + self._clutter(frame)

    def _clutter(self, frame: Frame) -> list[Detection]:
        """False alarms out of nothing, anywhere in the photo."""
        out = []
        for _ in range(self.rng.poisson(self.clutter_per_frame)):
            size = self.rng.uniform(5, 18)
            out.append(
                Detection(
                    self.rng.uniform(0, frame.image.shape[1]),
                    self.rng.uniform(0, frame.image.shape[0]),
                    size,
                    size,
                    float(np.clip(self.rng.normal(0.28, 0.12), 0.01, 0.99)),
                )
            )
        return out

    def _box(self, frame: Frame, target: Placed, score: float) -> Detection:
        px, py = frame.to_pixel(target.x, target.y)
        w, h = target.w / frame.gsd, target.h / frame.gsd
        jitter = max(0.5, 0.15 * max(w, h))  # localisation error grows with box size
        return Detection(
            px + self.rng.normal(0, jitter), py + self.rng.normal(0, jitter), w, h, float(np.clip(score, 0.01, 0.99))
        )


class StubbornDetector(SimulatedDetector):
    """The same stand-in, but it repeats its mistakes: a rock that looks like a person in one photo looks like one in
    every photo, and someone who blends in keeps blending in. SimulatedDetector rolls fresh dice for each photo, which
    flatters any strategy that takes a second look. Real detectors fall between the two. Only the clutter stays
    random."""

    def __init__(self, scene: Scene, seed: int = 0, **kwargs) -> None:
        super().__init__(scene, seed, **kwargs)
        luck = np.random.default_rng([seed, 1])
        self._luck = {id(t): (luck.random(), luck.normal()) for t in [*scene.persons, *scene.decoys]}

    def detect(self, frame: Frame, lowest: float | None = None) -> list[Detection]:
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
        return out + self._clutter(frame)
