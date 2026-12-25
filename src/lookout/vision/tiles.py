"""Running a detector on a photo of any size: cut it into tiles, and put the boxes found in them back together."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

CROP = 512  # pixels: the size of a tile, and of the crops the detector is trained on

Boxes = np.ndarray  # (n, 4) x0, y0, x1, y1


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
            inter / np.maximum(area[order], 1e-9) > 0.8
        )
        order = order[~duplicate]
    return np.array(keep, int)


def detect_tiled(
    predict: Callable[[list[np.ndarray]], list[tuple[Boxes, np.ndarray]]],
    image: np.ndarray,
    size: int = 512,
    overlap: int = 128,
    batch: int = 8,
) -> tuple[Boxes, np.ndarray]:
    """Run `predict` on overlapping tiles and merge the results into image
    coordinates. Tiles past the edge are padded with black, as in training."""
    h, w = image.shape[:2]
    corners = tile_corners(w, h, size, overlap)
    tiles = []
    for x, y in corners:
        tile = np.zeros((size, size, 3), np.uint8)
        part = image[y : y + size, x : x + size]
        tile[: part.shape[0], : part.shape[1]] = part
        tiles.append(tile)
    boxes, scores, cut = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, bool)]
    for start in range(0, len(tiles), batch):
        for (x, y), (b, s) in zip(corners[start:], predict(tiles[start : start + batch])):
            b = np.reshape(b, (-1, 4))
            # touching a tile edge that is not also the edge of the image
            cut.append(
                ((b[:, 0] < 2) & (x > 0))
                | ((b[:, 1] < 2) & (y > 0))
                | ((b[:, 2] > size - 2) & (x + size < w))
                | ((b[:, 3] > size - 2) & (y + size < h))
            )
            boxes.append(b + [x, y, x, y])
            scores.append(np.ravel(s))
    all_boxes, all_scores = np.concatenate(boxes), np.concatenate(scores)
    all_boxes[:, 0::2] = all_boxes[:, 0::2].clip(0, w)
    all_boxes[:, 1::2] = all_boxes[:, 1::2].clip(0, h)
    keep = nms(all_boxes, all_scores, cut=np.concatenate(cut))
    return all_boxes[keep], all_scores[keep]
