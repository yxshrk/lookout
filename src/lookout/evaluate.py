"""Score a person detector on labelled aerial photos, the way it will be used.

Whole photos are scored, not crops, so the false alarms from all the empty
ground count. Each photo is also scored shrunk, which is what the same scene
looks like from higher up: that gives detection rate against person size.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Boxes = np.ndarray  # (n, 4) x0, y0, x1, y1


def iou(a: Boxes, b: Boxes) -> np.ndarray:
    """Overlap of every box in a with every box in b: (len(a), len(b))."""
    a, b = np.reshape(a, (-1, 1, 4)), np.reshape(b, (1, -1, 4))
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def tile_corners(width: int, height: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Top-left corners of tiles covering the image, the last ones flush with its edge."""
    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        return sorted({*range(0, length - size, size - overlap), length - size})
    return [(x, y) for y in starts(height) for x in starts(width)]


def nms(boxes: Boxes, scores: np.ndarray, threshold: float = 0.5, cut: np.ndarray | None = None) -> np.ndarray:
    """Indices to keep. Boxes marked `cut` were sliced by a tile edge, so whole
    boxes win over them whatever the scores. A box is also a duplicate if it
    lies mostly inside a better one, as the sliced part of a person does."""
    keep: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.lexsort((-scores, np.zeros(len(scores)) if cut is None else cut))
    while len(order):
        i, order = order[0], order[1:]
        keep.append(int(i))
        wh = np.clip(np.minimum(boxes[i, 2:], boxes[order, 2:]) - np.maximum(boxes[i, :2], boxes[order, :2]), 0, None)
        inter = wh[:, 0] * wh[:, 1]
        duplicate = (inter / np.maximum(area[i] + area[order] - inter, 1e-9) > threshold) | (
            inter / np.maximum(area[order], 1e-9) > 0.8)
        order = order[~duplicate]
    return np.array(keep, int)


def detect_tiled(predict: Callable[[list[np.ndarray]], list[tuple[Boxes, np.ndarray]]], image: np.ndarray,
                 size: int = 512, overlap: int = 128, batch: int = 8) -> tuple[Boxes, np.ndarray]:
    """Run `predict` on overlapping tiles and merge the results into image
    coordinates. Tiles past the edge are padded with black, as in training."""
    h, w = image.shape[:2]
    corners = tile_corners(w, h, size, overlap)
    tiles = []
    for x, y in corners:
        tile = np.zeros((size, size, 3), np.uint8)
        part = image[y:y + size, x:x + size]
        tile[:part.shape[0], :part.shape[1]] = part
        tiles.append(tile)
    boxes, scores, cut = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, bool)]
    for start in range(0, len(tiles), batch):
        for (x, y), (b, s) in zip(corners[start:], predict(tiles[start:start + batch])):
            b = np.reshape(b, (-1, 4))
            # touching a tile edge that is not also the edge of the image
            cut.append(((b[:, 0] < 2) & (x > 0)) | ((b[:, 1] < 2) & (y > 0))
                       | ((b[:, 2] > size - 2) & (x + size < w)) | ((b[:, 3] > size - 2) & (y + size < h)))
            boxes.append(b + [x, y, x, y])
            scores.append(np.ravel(s))
    all_boxes, all_scores = np.concatenate(boxes), np.concatenate(scores)
    all_boxes[:, 0::2] = all_boxes[:, 0::2].clip(0, w)
    all_boxes[:, 1::2] = all_boxes[:, 1::2].clip(0, h)
    keep = nms(all_boxes, all_scores, cut=np.concatenate(cut))
    return all_boxes[keep], all_scores[keep]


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
        return {"recall": hits / self.people if self.people else 0.0,
                "precision": hits / len(reported) if len(reported) else 0.0,
                "false_alarms_per_photo": (len(reported) - hits) / self.photos if self.photos else 0.0}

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
    return Evaluation(scores[order], np.concatenate([e.correct for e in evaluations])[order],
                      sum(e.people for e in evaluations), sum(e.photos for e in evaluations))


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
