"""The trained high-altitude model: what covers the ground, learned from labelled flood photos.

It looks through the person detector's eyes. The detector's image backbone
already knows drone photos, so this model adds a small head to it that names
the cover every few pixels. Needs the `detector` extra (PyTorch and rfdetr).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .detector import best_device
from .scout import CLASSES, UNKNOWN

WATER, BUILDINGS = CLASSES.index("water"), CLASSES.index("buildings")

TILE = 384  # pixels; the backbone takes multiples of 32
SHARPEST, BLURRIEST = 0.13, 0.25  # metres per pixel the model works at; pictures outside this are resized to fit
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class GroundNet(nn.Module):
    """The backbone sees what things are, one answer per 16 pixels. A few layers on the picture itself add sharp edges."""

    def __init__(self, backbone: nn.Module, width: int = 96) -> None:
        super().__init__()
        block = lambda i, o, stride=1: nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.GroupNorm(8, o), nn.GELU())  # noqa: E731
        self.backbone = backbone
        self.levels = nn.ModuleList(nn.Conv2d(384, width, 1) for _ in range(4))
        self.mix = block(4 * width, 2 * width)
        self.edges = nn.Sequential(block(3, 32, 2), block(32, 48, 2))
        self.last = nn.Sequential(block(2 * width + 48, width), block(width, width), nn.Conv2d(width, len(CLASSES), 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(3, 1, 1), persistent=False)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """(n, 3, TILE, TILE) with values 0 to 1 -> a score for each class, every 4 pixels."""
        x = (pictures - self.mean) / self.std
        seen = self.mix(torch.cat([level(f) for level, f in zip(self.levels, self.backbone(x))], 1))
        edges = self.edges(x)
        return self.last(torch.cat([F.interpolate(seen, edges.shape[-2:], mode="bilinear", align_corners=False), edges], 1))


def detector_backbone(checkpoint: Path) -> nn.Module:
    from rfdetr import RFDETRSmall

    return RFDETRSmall(pretrain_weights=str(checkpoint), num_classes=1, device="cpu").model.model.backbone[0].encoder


class Photos(torch.utils.data.Dataset):
    """Squares put together from random pieces of photos, as sharp as a wide photo or as blurry as a satellite picture.

    Most of the ground in the photos is grass. Photos with water, roofs or trees are drawn as often as those with dry ground.
    """

    def __init__(self, folder: Path, length: int, seed: int = 0) -> None:
        self.length, self.seed = length, seed
        files = sorted(folder.glob("*.jpg"))
        shares = [np.bincount(np.asarray(Image.open(f.with_suffix(".png")))[::4, ::4].ravel(), minlength=256)[:len(CLASSES)] for f in files]
        shown = [[f for f, share in zip(files, shares) if share[k] > 0.05 * share.sum()] for k in range(len(CLASSES))]
        self.showing = [some for some in shown if some]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, i])
        picture, cover = np.zeros((TILE, TILE, 3), np.uint8), np.full((TILE, TILE), UNKNOWN, np.uint8)
        size = math.exp(rng.uniform(math.log(0.11), math.log(0.28)))  # metres per pixel
        cx, cy = rng.integers(TILE // 4, 3 * TILE // 4, 2)
        for x0, x1, y0, y1 in ((0, cx, 0, cy), (cx, TILE, 0, cy), (0, cx, cy, TILE), (cx, TILE, cy, TILE)):
            photo, labels = self._piece(rng, size)
            h, w = min(y1 - y0, photo.shape[0]), min(x1 - x0, photo.shape[1])
            top, left = rng.integers(0, photo.shape[0] - h + 1), rng.integers(0, photo.shape[1] - w + 1)
            picture[y0:y0 + h, x0:x0 + w] = photo[top:top + h, left:left + w]
            cover[y0:y0 + h, x0:x0 + w] = labels[top:top + h, left:left + w]
        picture = repainted(picture, cover, rng)
        if rng.random() < 0.5:
            small = max(16, round(TILE * size / rng.uniform(0.35, 0.95)))
            picture = blurred(picture, small)
        picture = torch.from_numpy(recoloured(picture, rng)).permute(2, 0, 1)
        return picture, torch.from_numpy(cover[2::4, 2::4].astype(np.int64))

    def _piece(self, rng: np.random.Generator, size: float) -> tuple[np.ndarray, np.ndarray]:
        from ..training.floodnet import SMALL_GSD

        some = self.showing[rng.integers(len(self.showing))]
        file = some[rng.integers(len(some))]
        photo, labels = Image.open(file), Image.open(file.with_suffix(".png"))
        to = tuple(round(v * SMALL_GSD / size) for v in photo.size)
        photo, labels = np.asarray(photo.resize(to, Image.Resampling.BILINEAR)), np.asarray(labels.resize(to, Image.Resampling.NEAREST))
        turns, flip = rng.integers(4), rng.random() < 0.5
        photo, labels = np.rot90(photo, turns), np.rot90(labels, turns)
        return (photo[:, ::-1], labels[:, ::-1]) if flip else (photo, labels)


def repainted(picture: np.ndarray, cover: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Floods elsewhere look different: brown or grey water, roofs of pale metal or red tiles. The labels say where both
    are, so they can be given any colour, and the model has to go by shape, texture and surroundings."""
    from scipy import ndimage

    out = picture.astype(np.float32)
    light = out.mean(2)
    if rng.random() < 0.6:
        water = cover == WATER
        warmth = rng.uniform(-0.1, 0.6)
        colour = rng.uniform(45, 150) * np.array([1 + warmth, 1, 1 - warmth], np.float32)
        if water.any():
            ripples = (light[water] - light[water].mean()) * rng.uniform(0.2, 1) + rng.normal(0, rng.uniform(0, 6), water.sum())
            out[water] = colour + ripples[:, None]
    roofs, count = ndimage.label(cover == BUILDINGS)
    for i, where in enumerate(ndimage.find_objects(roofs), 1):
        if rng.random() < 0.4:
            continue
        roof = roofs[where] == i
        strong = rng.uniform(-0.4, 0.4, 3) if rng.random() < 0.3 else rng.uniform(-0.06, 0.06, 3)
        colour = rng.uniform(80, 235) * (1 + strong)
        shade = light[where] / max(light[where][roof].mean(), 1)
        y, x = np.mgrid[:roof.shape[0], :roof.shape[1]]
        angle, ribs = rng.uniform(0, math.pi), rng.uniform(1.5, 5)  # corrugated sheets
        shade = 1 + (shade - 1) * rng.uniform(0.3, 1) + rng.uniform(0, 0.12) * np.sin((x * math.cos(angle) + y * math.sin(angle)) * 2 * math.pi / ribs)
        out[where][roof] = (shade[..., None] * colour)[roof]
    return np.clip(out, 0, 255).astype(np.uint8)


def blurred(picture: np.ndarray, small: int) -> np.ndarray:
    """What is left after passing through a picture only `small` pixels wide."""
    image = Image.fromarray(picture)
    return np.asarray(image.resize((small, small), Image.Resampling.BOX).resize(image.size, Image.Resampling.BICUBIC))


def recoloured(picture: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Other light, other cameras, and water of another colour. Values 0 to 1."""
    x = picture.astype(np.float32) / 255
    x = x * rng.uniform(0.8, 1.2, 3).astype(np.float32)  # a tint
    grey = x.mean(2, keepdims=True)
    x = grey + (x - grey) * np.float32(rng.uniform(0.5, 1.5))
    middle = x.mean()
    x = middle + (x - middle) * np.float32(rng.uniform(0.7, 1.3)) + np.float32(rng.uniform(-0.12, 0.12))
    return np.clip(x, 0, 1) ** np.float32(math.exp(rng.uniform(-0.25, 0.25)))


def train(data: Path, detector: Path, out: Path, steps: int = 1500, batch: int = 8, whole: bool = False, device: str | None = None,
          workers: int = 4, seed: int = 0) -> Path:
    """Train the head, and with `whole` the backbone as well, slowly. Keeps the version that does best on validation photos."""
    device = device or best_device()
    torch.manual_seed(seed)
    net = GroundNet(detector_backbone(detector)).to(device)
    net.backbone.requires_grad_(whole)
    head = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": head, "lr": 1e-3}] + ([{"params": list(net.backbone.parameters()), "lr": 2e-5}] if whole else [])
    optimiser = torch.optim.AdamW(groups, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1, (s + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    load = torch.utils.data.DataLoader(Photos(data / "train", steps * batch, seed), batch, num_workers=workers, persistent_workers=False)
    out.mkdir(parents=True, exist_ok=True)
    best, started, recent = 0.0, time.time(), []
    for step, (pictures, cover) in enumerate(load, 1):
        net.train()
        net.backbone.train(whole)
        loss = F.cross_entropy(net(pictures.to(device)), cover.to(device), ignore_index=UNKNOWN, label_smoothing=0.05)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        recent.append(loss.detach())
        if step % max(1, steps // 10) == 0:
            score = mean_overlap(sum(confusion(GroundScout(net), data / "valid", native, limit=50, repaint=repaint)
                                     for native in (None, 0.79) for repaint in (False, True)))
            print(f"step {step}/{steps}  loss {torch.stack(recent).mean().item():.3f}  validation overlap {score:.3f}  "
                  f"{time.time() - started:.0f} s", flush=True)
            recent = []
            if score > best:
                best = score
                keep = {k: v.cpu() for k, v in net.state_dict().items() if whole or not k.startswith("backbone.")}
                torch.save({"net": keep, "detector": str(detector), "whole": whole, "validation": score}, out / "best.pth")
    return out / "best.pth"


class GroundScout:
    """A `Scout` that runs a trained GroundNet on pictures of any size, tile by tile."""

    def __init__(self, net: GroundNet, batch: int = 8) -> None:
        self.net, self.batch = net, batch

    @classmethod
    def load(cls, checkpoint: str | Path, device: str | None = None) -> GroundScout:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = GroundNet(detector_backbone(Path(saved["detector"])))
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
        ramp = np.minimum(np.arange(TILE // 4) + 1, TILE // 4 - np.arange(TILE // 4)).clip(max=TILE // 16).astype(np.float32)
        weight = np.outer(ramp, ramp)  # the middle of a tile knows more about its surroundings than the edge
        device = next(self.net.parameters()).device
        for i in range(0, len(corners), self.batch):
            some = corners[i:i + self.batch]
            tiles = np.zeros((len(some), TILE, TILE, 3), np.float32)
            for tile, (x, y) in zip(tiles, some):
                piece = picture[y:y + TILE, x:x + TILE]
                tile[:piece.shape[0], :piece.shape[1]] = piece / np.float32(255)
            scores = self.net(torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device)).softmax(1).cpu().numpy()
            for score, (x, y) in zip(scores, some):
                there = total[:, y // 4:(y + TILE) // 4, x // 4:(x + TILE) // 4]
                there += (score * weight)[:, :there.shape[1], :there.shape[2]]
        return total.argmax(0).astype(np.uint8)


def _starts(length: int, step: int) -> list[int]:
    """Where tiles begin, so that they overlap and the last one ends at the edge."""
    last = max(0, math.ceil((length - TILE) / 4) * 4)
    return sorted({*range(0, last, step), last})


def confusion(scout, folder: Path, native: float | None = None, limit: int | None = None, repaint: bool = False) -> np.ndarray:
    """Pixels by (true class, answer) over a folder of shrunk photos. `native` first blurs them to that many metres per
    pixel, like a satellite picture. `repaint` gives water and roofs other colours, the same ones every time."""
    from ..training.floodnet import SMALL_GSD

    files = sorted(folder.glob("*.jpg"), key=lambda f: int(f.stem))
    counts = np.zeros((len(CLASSES), len(CLASSES)), np.int64)
    for file in files[:: max(1, len(files) // limit)] if limit else files:
        photo, gsd, truth = Image.open(file), SMALL_GSD, np.asarray(Image.open(file.with_suffix(".png")))
        if repaint:
            photo = Image.fromarray(repainted(np.asarray(photo), truth, np.random.default_rng(int(file.stem))))
        if native:
            photo, gsd = photo.resize(tuple(max(8, round(v * SMALL_GSD / native)) for v in photo.size), Image.Resampling.BOX), native
        answer = Image.fromarray(scout.analyse(np.asarray(photo), gsd))
        answer = np.asarray(answer.resize(truth.shape[::-1], Image.Resampling.NEAREST))
        known = truth != UNKNOWN
        counts += np.bincount(truth[known].astype(int) * len(CLASSES) + answer[known], minlength=len(CLASSES) ** 2).reshape(counts.shape)
    return counts


def overlaps(counts: np.ndarray) -> np.ndarray:
    """For each class, the ground both agree on as a share of the ground either of them gives it."""
    both = np.diag(counts)
    return both / np.maximum(counts.sum(0) + counts.sum(1) - both, 1)


def mean_overlap(counts: np.ndarray) -> float:
    return float(overlaps(counts).mean())
