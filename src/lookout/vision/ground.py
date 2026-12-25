"""The trained high-altitude model: what covers the ground, learned from labelled flood photos.

It looks through the person detector's eyes. The detector's image backbone
already knows drone photos, so this model adds a small head to it that names
the cover every few pixels. Needs the `detector` extra (PyTorch and rfdetr).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ..paths import ROOT
from .scout import CLASSES
from .trained_detector import best_device

TILE = 384  # pixels; the backbone takes multiples of 32
SHARPEST, BLURRIEST = 0.13, 0.25  # metres per pixel the model works at; pictures outside this are resized to fit
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class GroundNet(nn.Module):
    """The backbone sees what things are, one answer per 16 pixels. A few layers on the picture itself add sharp
    edges."""

    def __init__(self, backbone: nn.Module, width: int = 96) -> None:
        super().__init__()
        self.backbone = backbone
        self.levels = nn.ModuleList(nn.Conv2d(384, width, 1) for _ in range(4))
        self.mix = _block(4 * width, 2 * width)
        self.edges = nn.Sequential(_block(3, 32, 2), _block(32, 48, 2))
        self.last = nn.Sequential(
            _block(2 * width + 48, width), _block(width, width), nn.Conv2d(width, len(CLASSES), 1)
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(3, 1, 1), persistent=False)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """(n, 3, TILE, TILE) with values 0 to 1 -> a score for each class, every 4 pixels."""
        x = (pictures - self.mean) / self.std
        seen = self.mix(torch.cat([level(f) for level, f in zip(self.levels, self.backbone(x))], 1))
        edges = self.edges(x)
        return self.last(
            torch.cat([F.interpolate(seen, edges.shape[-2:], mode="bilinear", align_corners=False), edges], 1)
        )


def _block(channels_in: int, channels_out: int, stride: int = 1) -> nn.Module:
    return nn.Sequential(nn.Conv2d(channels_in, channels_out, 3, stride, 1), nn.GroupNorm(8, channels_out), nn.GELU())


def detector_backbone(checkpoint: Path) -> nn.Module:
    from rfdetr import RFDETRSmall

    return RFDETRSmall(pretrain_weights=str(checkpoint), num_classes=1, device="cpu").model.model.backbone[0].encoder


class GroundScout:
    """A `Scout` that runs a trained GroundNet on pictures of any size, tile by tile."""

    def __init__(self, net: GroundNet, batch: int = 8) -> None:
        self.net, self.batch = net, batch

    @classmethod
    def load(cls, checkpoint: str | Path, device: str | None = None) -> GroundScout:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = GroundNet(detector_backbone(ROOT / saved["detector"]))
        missing, extra = net.load_state_dict(saved["net"], strict=False)
        if extra or any(not k.startswith("backbone.") for k in missing) or (saved["whole"] and missing):
            raise ValueError(f"{checkpoint} does not fit this version of the model")
        return cls(net.to(device or best_device()))

    @torch.no_grad()
    def analyse(self, image: np.ndarray, gsd: float) -> np.ndarray:
        """A grid of class numbers covering the whole image, one for every 4 pixels the model works on."""
        self.net.eval()
        scale = gsd / min(max(gsd, SHARPEST), BLURRIEST)
        width, height = (max(4, round(v * scale / 4) * 4) for v in (image.shape[1], image.shape[0]))
        resample = Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BOX
        picture = np.asarray(Image.fromarray(image).resize((width, height), resample))
        step = TILE * 3 // 4
        corners = [(x, y) for y in _starts(height, step) for x in _starts(width, step)]
        total = np.zeros((len(CLASSES), height // 4, width // 4), np.float32)
        ramp = (
            np.minimum(np.arange(TILE // 4) + 1, TILE // 4 - np.arange(TILE // 4))
            .clip(max=TILE // 16)
            .astype(np.float32)
        )
        weight = np.outer(ramp, ramp)  # the middle of a tile knows more about its surroundings than the edge
        device = next(self.net.parameters()).device
        for i in range(0, len(corners), self.batch):
            some = corners[i : i + self.batch]
            tiles = np.zeros((len(some), TILE, TILE, 3), np.float32)
            for tile, (x, y) in zip(tiles, some):
                piece = picture[y : y + TILE, x : x + TILE]
                tile[: piece.shape[0], : piece.shape[1]] = piece / np.float32(255)
            scores = self.net(torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device)).softmax(1).cpu().numpy()
            for score, (x, y) in zip(scores, some):
                there = total[:, y // 4 : (y + TILE) // 4, x // 4 : (x + TILE) // 4]
                there += (score * weight)[:, : there.shape[1], : there.shape[2]]
        return total.argmax(0).astype(np.uint8)


def _starts(length: int, step: int) -> list[int]:
    """Where tiles begin, so that they overlap and the last one ends at the edge."""
    last = max(0, math.ceil((length - TILE) / 4) * 4)
    return sorted({*range(0, last, step), last})
