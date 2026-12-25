"""Score a person detector on labelled aerial photos, the way it will be used.

Whole photos are scored, not crops, so the false alarms from all the empty
ground count. Each photo is also scored shrunk, which is what the same scene
looks like from higher up: that gives detection rate against person size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..vision.tiles import Boxes


def iou(a: Boxes, b: Boxes) -> np.ndarray:
    """Overlap of every box in a with every box in b: (len(a), len(b))."""
    a, b = np.reshape(a, (-1, 1, 4)), np.reshape(b, (1, -1, 4))
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    return inter / np.maximum(_areas(a) + _areas(b) - inter, 1e-9)


def _areas(boxes: Boxes) -> np.ndarray:
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


@dataclass
class Evaluation:
    """Every detection over a set of photos, best score first."""

    scores: np.ndarray
    correct: np.ndarray  # whether each detection is a person not already found
    people: int
    photos: int

    def ap(self) -> float:
        """Average precision: area under the precision–recall curve."""
        if self.people == 0 or len(self.scores) == 0:
            return 0.0
        hits = np.cumsum(self.correct)
        recall, precision = hits / self.people, hits / np.arange(1, len(hits) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        return float(np.sum(np.diff(recall, prepend=0.0) * precision))

    def at(self, threshold: float) -> dict[str, float]:
        """Recall, precision and false alarms per photo, reporting scores >= threshold."""
        reported = self.correct[self.scores >= threshold]
        hits = int(reported.sum())
        return {
            "recall": hits / self.people if self.people else 0.0,
            "precision": hits / len(reported) if len(reported) else 0.0,
            "false_alarms_per_photo": (len(reported) - hits) / self.photos if self.photos else 0.0,
        }

    def best_threshold(self) -> float:
        """The score cut-off with the best F1. Choose it on validation photos, never on test."""
        if not self.correct.any():
            return 0.5
        hits = np.cumsum(self.correct)
        f1 = 2 * hits / (np.arange(1, len(hits) + 1) + self.people)
        return float(self.scores[int(np.argmax(f1))])


def pool(evaluations: list[Evaluation]) -> Evaluation:
    """Treat several evaluations as one, for example the same photos at every scale."""
    scores = np.concatenate([e.scores for e in evaluations])
    order = np.argsort(-scores, kind="stable")
    return Evaluation(
        scores[order],
        np.concatenate([e.correct for e in evaluations])[order],
        sum(e.people for e in evaluations),
        sum(e.photos for e in evaluations),
    )


def evaluate(results: list[tuple[Boxes, np.ndarray, Boxes]], min_iou: float = 0.5) -> Evaluation:
    """`results` holds (detected boxes, scores, true boxes) per photo. Detections
    claim people best score first, and a second box on the same person is a false alarm."""
    scores, correct, people = [], [], 0
    for boxes, s, truth in results:
        people += len(truth)
        overlaps = iou(boxes, truth)
        free = np.ones(len(truth), bool)
        for i in np.argsort(-np.asarray(s), kind="stable"):
            candidates = np.where(free, overlaps[i], -1.0)
            j = int(candidates.argmax()) if len(truth) else -1
            hit = j >= 0 and candidates[j] >= min_iou
            if hit:
                free[j] = False
            scores.append(float(s[i]))
            correct.append(hit)
    order = np.argsort(-np.array(scores, float), kind="stable")
    return Evaluation(np.array(scores, float)[order], np.array(correct, bool)[order], people, len(results))
