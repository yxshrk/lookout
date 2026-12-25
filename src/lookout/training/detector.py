"""Fine-tuning the person detector, and scoring it on whole photos. Needs the `detector` extra."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ..vision.trained_detector import TrainedDetector, best_device
from .evaluate import Evaluation, evaluate
from .heridal import Box


def train(
    crops: Path,
    out: Path,
    epochs: int = 12,
    batch_size: int | None = None,
    device: str | None = None,
    resume: Path | None = None,
    start: Path | None = None,
    workers: int = 2,
    seed: int = 0,
) -> Path:
    """Fine-tune RF-DETR Small on a folder of crops, from `start` or else from
    its COCO weights. `resume` instead carries on an interrupted run. Returns
    the checkpoint with the best validation mAP."""
    device = device or best_device()
    from rfdetr import RFDETRSmall

    if batch_size is None:
        batch_size = 8 if device.startswith("cuda") else 2  # on an M5, 4 is no faster and takes twice the memory
    model = RFDETRSmall(num_classes=1, **({"pretrain_weights": str(start)} if start else {}))
    model.train(
        dataset_dir=str(Path(crops).resolve()),
        output_dir=str(Path(out).resolve()),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=max(1, 16 // batch_size),
        device=device,
        num_workers=workers,
        seed=seed,
        resume=str(resume) if resume else None,
        multi_scale=False,  # the crops already cover a range of scales
        # rfdetr's default keeps the learning rate flat for 100 epochs; a short run needs it to come down
        lr_scheduler="cosine",
        lr_scheduler_kwargs={"min_factor": 0.05},
        warmup_epochs=min(0.5, epochs / 10),
        checkpoint_interval=1,  # so an interrupted run loses at most one epoch
        tensorboard=False,
        progress_bar="tqdm",
    )
    return Path(out) / "checkpoint_best_total.pth"


def evaluate_photos(
    detector: TrainedDetector,
    load: Callable[[str], tuple[Image.Image, list[Box]]],
    photo_ids: list[str],
    scale: int = 1,
    min_score: float = 0.05,
) -> Evaluation:
    """Score whole photos, shrunk by `scale` to look as they would from higher up."""
    results = []
    for photo_id in photo_ids:
        photo, people = load(photo_id)
        boxes, scores = detector.boxes(np.asarray(photo.reduce(scale) if scale > 1 else photo), min_score)
        truth = np.array(people, float).reshape(-1, 4) / scale
        results.append((boxes, scores, truth))
    return evaluate(results)
