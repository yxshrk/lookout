"""The trained person detector: RF-DETR Small, fine-tuned on crops of aerial photos.

Needs the `detector` extra (PyTorch and rfdetr), which is why nothing else in
the package imports this module at load time.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..aircraft import Frame
from .detect import Detection, Detector
from .sight import Sight
from .tiles import CROP, Boxes, detect_tiled


def best_device() -> str:
    # A Mac's GPU shares memory with everything else. Fail with an error rather
    # than push the whole machine into swap. Read when PyTorch first uses the GPU.
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class TrainedDetector(Detector):
    """Runs a fine-tuned checkpoint on images of any size, in overlapping tiles."""

    def __init__(
        self,
        checkpoint: str | Path,
        threshold: float = 0.5,
        device: str | None = None,
        overlap: int = 128,
        batch: int = 8,
        sight: Sight = Sight(),
    ) -> None:
        device = device or best_device()
        from rfdetr import RFDETRSmall

        self.model = RFDETRSmall(pretrain_weights=str(checkpoint), num_classes=1, device=device)
        self.threshold, self.sight = threshold, sight
        self.overlap = overlap
        self.batch = batch

    def _predict(self, tiles: list[np.ndarray], threshold: float) -> list[tuple[Boxes, np.ndarray]]:
        found = self.model.predict(tiles, threshold=threshold, include_source_image=False)
        found = found if isinstance(found, list) else [found]
        return [(np.asarray(f.xyxy, float), np.asarray(f.confidence, float)) for f in found]

    def boxes(self, image: np.ndarray, threshold: float | None = None) -> tuple[Boxes, np.ndarray]:
        cut = self.threshold if threshold is None else threshold
        return detect_tiled(lambda tiles: self._predict(tiles, cut), image, CROP, self.overlap, self.batch)

    def detect(self, frame: Frame, lowest: float | None = None) -> list[Detection]:
        boxes, scores = self.boxes(frame.image, lowest)
        return [
            Detection((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float(s))
            for (x0, y0, x1, y1), s in zip(boxes, scores)
        ]
