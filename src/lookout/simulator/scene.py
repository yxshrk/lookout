"""The ground the simulated drone flies over, and what is on it.

A Scene is one large top-down image of the ground, its scale in metres per
pixel (the ground sampling distance, "GSD"), and where the missing people
really are. World coordinates are metres from the image's top-left corner,
x to the right and y down, so a world point (x, y) is pixel (x / gsd, y / gsd).

load_orthophoto() makes one from a real map, such as those on OpenAerialMap,
with nobody on it yet; people.py puts people there. country.py paints a whole
scene without any map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .bigmap import TiledGround


@dataclass(frozen=True)
class Placed:
    """Something on the ground: a missing person, or a person-sized decoy."""

    x: float  # centre, metres
    y: float
    w: float  # axis-aligned extent, metres
    h: float
    occluded: bool = False  # partly hidden under tree canopy

    @property
    def size(self) -> float:
        """Longest side in metres, which drives how many pixels it covers."""
        return max(self.w, self.h)


@dataclass
class Scene:
    name: str
    image: np.ndarray | TiledGround  # (H, W, 3) uint8
    gsd: float  # metres per pixel
    persons: list[Placed]
    decoys: list[Placed] = field(default_factory=list)
    trails: list[list[tuple[float, float]]] = field(default_factory=list)  # polylines, metres
    valid: np.ndarray | None = None  # bool grid over the same area: where there is real ground; None means everywhere

    @property
    def width_m(self) -> float:
        return self.image.shape[1] * self.gsd

    @property
    def height_m(self) -> float:
        return self.image.shape[0] * self.gsd


def load_orthophoto(path: str | Path, gsd: float, target_gsd: float = 0.05, name: str | None = None) -> Scene:
    """Load a drone orthomosaic (GeoTIFF, PNG or JPEG) as an empty scene.

    `gsd` is the file's metres per pixel; OpenAerialMap lists it for each
    image. The image is resampled to `target_gsd`, the simulator's working
    resolution, using a built-in overview when the GeoTIFF has one so the
    full-resolution image never has to fit in memory. Areas outside the
    mapped footprint (transparent, or pure black when there is no alpha
    channel) are marked as not valid ground.
    """
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        pixels, source_gsd = _read_geotiff(path, gsd, target_gsd)
    else:
        limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # orthophotos are legitimately huge
        try:
            img = Image.open(path)
            has_alpha = "A" in img.getbands() or "transparency" in img.info
            pixels, source_gsd = np.asarray(img.convert("RGBA" if has_alpha else "RGB")), gsd
        finally:
            Image.MAX_IMAGE_PIXELS = limit

    if pixels.dtype == np.uint16:
        pixels = (pixels >> 8).astype(np.uint8)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    rgb = np.ascontiguousarray(pixels[..., :3])
    valid = pixels[..., 3] > 0 if pixels.shape[2] >= 4 else rgb.any(axis=2)

    h, w = rgb.shape[:2]
    size = (max(1, round(w * source_gsd / target_gsd)), max(1, round(h * source_gsd / target_gsd)))
    rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BOX))
    # a resampled pixel is valid only if all the ground it covers was
    valid = np.asarray(Image.fromarray(valid.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)) == 255
    rgb = np.where(valid[..., None], rgb, 0).astype(np.uint8)
    return Scene(name=name or path.stem, image=rgb, gsd=target_gsd, persons=[], valid=valid)


def _read_geotiff(path: Path, gsd: float, target_gsd: float) -> tuple[np.ndarray, float]:
    """Read the coarsest pyramid level that is still at least as sharp as
    `target_gsd`. Returns (H, W, channels) pixels and that level's gsd."""
    import logging

    import tifffile  # optional: only needed for GeoTIFFs

    # GDAL often writes a no-data value that does not fit 8-bit pixels (e.g. -10000);
    # tifffile logs a warning per page. No-data is detected from the pixels instead.
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        levels = getattr(series, "levels", None) or [series]
        full_w = levels[0].shape[levels[0].axes.index("X")]
        chosen = levels[0]
        for level in levels:
            if gsd * full_w / level.shape[level.axes.index("X")] <= target_gsd:
                chosen = level
        pixels = chosen.asarray()
        axes = chosen.axes
        level_gsd = gsd * full_w / chosen.shape[axes.index("X")]
    if axes.startswith("S") or axes.startswith("C"):  # planar: channels first
        pixels = np.moveaxis(pixels, 0, -1)
    while pixels.ndim > 3:  # drop leading singleton axes such as a sample index
        pixels = pixels[0]
    return pixels, level_gsd
