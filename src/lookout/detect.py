"""Person detectors: anything that turns a Frame into scored boxes.

The trained detector comes in a later milestone. Until then,
SimulatedDetector stands in for it so search strategies can be compared
now. It reads the ground truth and misbehaves the way small-object
detectors do: people a few pixels tall are usually missed, people under
canopy are harder, person-sized decoys sometimes fire, and the background
produces occasional low-scoring false alarms. Its numbers say how well a
strategy searches given a detector like this; they say nothing about how
good a real detector is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .scene import Scene, Target
from .sim import Frame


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
