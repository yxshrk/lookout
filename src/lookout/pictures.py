"""Pictures as files for the page: the drone's photos, what covers the ground in them, and whole maps."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .simulator.bigmap import TiledGround
from .vision.scout import CLASSES

MAP_PX = 2600  # width of the pictures the page draws as its map

COLOURS = {"water": (74, 144, 255), "buildings": (255, 138, 76), "trees": (63, 185, 80), "dry ground": (240, 214, 110)}


def jpeg(pixels, quality: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", quality=quality)
    return out.getvalue()


def painted(classes: np.ndarray) -> bytes:
    """What the high-altitude model saw, one colour per kind of ground."""
    out = io.BytesIO()
    colours = np.zeros((256, 4), np.uint8)  # anything that is not a class stays see-through
    colours[: len(CLASSES)] = [(*COLOURS[name], 255) for name in CLASSES]
    Image.fromarray(colours[classes]).save(out, "PNG")
    return out.getvalue()


def shrunk(image: np.ndarray | TiledGround) -> bytes:
    """A whole map, small enough for the page."""
    if isinstance(image, TiledGround):
        return jpeg(image.small(MAP_PX), 85)
    height, width = image.shape[:2]
    size = min(width, MAP_PX), round(height * min(width, MAP_PX) / width)
    return jpeg(np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX, reducing_gap=2)), 85)
