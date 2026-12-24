"""The trained person detector: RF-DETR Small, fine-tuned on crops of aerial photos.

Needs the `detector` extra (PyTorch and rfdetr), which is why nothing else in
the package imports this module at load time.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ..drone.belief import Sight
from ..simulator.sim import Frame
from ..training.evaluate import Boxes, Evaluation, detect_tiled, evaluate
from ..training.heridal import CROP, Box
from .detect import Detection


def best_device() -> str:
    # A Mac's GPU shares memory with everything else. Fail with an error rather
    # than push the whole machine into swap. Read when PyTorch first uses the GPU.
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(crops: Path, out: Path, epochs: int = 12, batch_size: int | None = None, device: str | None = None,
          resume: Path | None = None, start: Path | None = None, workers: int = 2, seed: int = 0) -> Path:
    """Fine-tune RF-DETR Small on a folder of crops, from `start` or else from
    its COCO weights. `resume` instead carries on an interrupted run. Returns
    the checkpoint with the best validation mAP."""
    device = device or best_device()
    from rfdetr import RFDETRSmall

    if batch_size is None:
        batch_size = 8 if device.startswith("cuda") else 2  # on an M5, 4 is no faster and takes twice the memory
    model = RFDETRSmall(num_classes=1, **({"pretrain_weights": str(start)} if start else {}))
    model.train(
        dataset_dir=str(Path(crops).resolve()), output_dir=str(Path(out).resolve()),
        epochs=epochs, batch_size=batch_size, grad_accum_steps=max(1, 16 // batch_size),
        device=device, num_workers=workers, seed=seed,
        resume=str(resume) if resume else None,
        multi_scale=False,  # the crops already cover a range of scales
        # rfdetr's default keeps the learning rate flat for 100 epochs; a short run needs it to come down
        lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.05}, warmup_epochs=min(0.5, epochs / 10),
        checkpoint_interval=1,  # so an interrupted run loses at most one epoch
        tensorboard=False, progress_bar="tqdm",
    )
    return Path(out) / "checkpoint_best_total.pth"


class TrainedDetector:
    """Runs a fine-tuned checkpoint on images of any size, in overlapping tiles."""

    def __init__(self, checkpoint: str | Path, threshold: float = 0.5, device: str | None = None,
                 overlap: int = 128, batch: int = 8, sight: Sight = Sight()) -> None:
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

    def detect(self, frame: Frame) -> list[Detection]:
        boxes, scores = self.boxes(frame.image)
        return [Detection((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float(s))
                for (x0, y0, x1, y1), s in zip(boxes, scores)]


def evaluate_photos(detector: TrainedDetector, load: Callable[[str], tuple[Image.Image, list[Box]]],
                    photo_ids: list[str], scale: int = 1, min_score: float = 0.05) -> Evaluation:
    """Score whole photos, shrunk by `scale` to look as they would from higher up."""
    results = []
    for photo_id in photo_ids:
        photo, people = load(photo_id)
        boxes, scores = detector.boxes(np.asarray(photo.reduce(scale) if scale > 1 else photo), min_score)
        truth = np.array(people, float).reshape(-1, 4) / scale
        results.append((boxes, scores, truth))
    return evaluate(results)
