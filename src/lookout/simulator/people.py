"""Putting people and decoys into a picture of the ground: painting one, and choosing where they go.

What a person looks like from above is worked out in figures.py. A decoy is a tarp, a bag or a piece of litter."""

from __future__ import annotations

import io
import math
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from .bigmap import TiledGround
from .body import ADULT_M, POSES, WEARING
from .figures import CLEAR_DAY, Light, figure
from .scene import Placed, Scene

# decoys come in the colours people wear, so a colour alone never gives a person away
COLOURS = list(WEARING.values())


def how_many(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    """A number from the smallest to the largest of `bounds`, both included."""
    return int(rng.integers(bounds[0], bounds[1] + 1))


def paint_person(
    image: Image.Image | np.ndarray | TiledGround,
    rng: np.random.Generator,
    x: float,
    y: float,
    gsd: float,
    pose: str | None = None,
    wearing: str | tuple | None = None,
    height: float | None = None,
    water: float = 0.0,
    light: Light = CLEAR_DAY,
    origin: tuple[int, int] = (0, 0),
) -> Placed:
    """Put a person on the ground with their middle at (x, y) metres, perhaps standing in `water` metres of water.
    `wearing` is a colour's name or its red, green and blue. `origin` is the pixel of the whole map, as row and column,
    that `image` starts at, when it is only a piece of it."""
    pose = pose or POSES[int(rng.integers(len(POSES)))]
    wearing = wearing if wearing is not None else list(WEARING)[int(rng.integers(len(WEARING)))]
    column, row = math.floor(x / gsd), math.floor(y / gsd)
    body = figure(
        rng, gsd, pose, wearing, light, height or ADULT_M, offset=(x / gsd - column, y / gsd - row), water=water
    )
    wide, high = image.size if isinstance(image, Image.Image) else (image.shape[1], image.shape[0])
    left, top = column + body.left, row + body.top  # the part of the figure past the map's edge is left out
    x0, x1 = max(0, left), min(wide, left + body.cover.shape[1])
    y0, y1 = max(0, top), min(high, top + body.cover.shape[0])
    if isinstance(image, Image.Image):
        ground = np.asarray(image.crop((x0, y0, x1, y1)))
        image.paste(Image.fromarray(body.over(ground, y0 - top, x0 - left)), (x0, y0))
    else:
        image[y0:y1, x0:x1] = body.over(image[y0:y1, x0:x1], y0 - top, x0 - left)
        if light.jpeg:
            _resave(image, y0, y1, x0, x1, light.jpeg, origin)
    return Placed(x, y, body.w, body.h)


def _resave(
    image: np.ndarray | TiledGround, y0: int, y1: int, x0: int, x1: int, quality: int, origin: tuple[int, int]
) -> None:
    """Save the painted part of a map again the way the map was saved, as JPEG on the map's own blocks of 16 pixels,
    with colour at half the detail. Otherwise a pasted person is the only thing in the photo without its marks."""
    oy, ox = origin
    high, wide = image.shape[:2]
    a, c = max(0, (y0 + oy) // 16 * 16 - oy), max(0, (x0 + ox) // 16 * 16 - ox)
    b, d = min(high, -(-(y1 + oy) // 16) * 16 - oy), min(wide, -(-(x1 + ox) // 16) * 16 - ox)
    saved = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(image[a:b, c:d]))).save(
        saved, "JPEG", quality=quality, subsampling=2
    )
    image[a:b, c:d] = np.asarray(Image.open(saved).convert("RGB"))


def paint_decoy(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x: float, y: float, gsd: float) -> Placed:
    """A tarp, bag or piece of litter: person-sized and person-coloured."""
    length, width = rng.uniform(0.5, 1.8), rng.uniform(0.4, 1.0)
    colour = COLOURS[int(rng.integers(len(COLOURS)))]
    w, h = paint_ellipse(draw, x, y, length, width, rng.uniform(0, math.pi), colour, gsd, sides=4)
    return Placed(x, y, w, h)


def paint_ellipse(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    length: float,
    width: float,
    angle: float,
    colour: tuple[int, int, int],
    gsd: float,
    sides: int = 24,
) -> tuple[float, float]:
    """Fill a rotated ellipse (or, with sides=4, a diamond-ish quad) centred at
    (x, y) metres, `length` along `angle`. Returns its axis-aligned extent in metres."""
    t = np.linspace(0, 2 * math.pi, sides, endpoint=False) + (math.pi / 4 if sides == 4 else 0)
    ex, ey = length / 2 * np.cos(t), width / 2 * np.sin(t)
    if sides == 4:  # corners of a rectangle rather than a diamond
        ex, ey = np.sign(ex) * length / 2, np.sign(ey) * width / 2
    c, s = math.cos(angle), math.sin(angle)
    xs, ys = x + ex * c - ey * s, y + ex * s + ey * c
    draw.polygon([(float(px / gsd), float(py / gsd)) for px, py in zip(xs, ys)], fill=colour)
    return float(xs.max() - xs.min()), float(ys.max() - ys.min())


def place_people(
    background: Scene,
    seed: int,
    persons: tuple[int, int] = (1, 4),
    decoys: tuple[int, int] = (6, 14),
    margin_m: float = 5.0,
) -> Scene:
    """Paint missing people and person-sized decoys onto real ground.

    People only go on open ground: inside the mapped area, away from its
    edges, and not on the darkest patches (tree canopy and deep shadow),
    since a person painted there would sit on top of the tree rather than
    under it. So unlike synthetic scenes, nobody here is occluded.
    """
    rng = np.random.default_rng(seed)
    gsd = background.gsd
    open_cells, cell_m = open_ground(background, margin_m)
    if not open_cells.any():
        raise ValueError(f"{background.name}: no open ground to place people on")
    ys, xs = np.nonzero(open_cells)

    def spot() -> tuple[float, float]:
        i = int(rng.integers(len(xs)))
        return float((xs[i] + rng.random()) * cell_m), float((ys[i] + rng.random()) * cell_m)

    image = Image.fromarray(background.image).copy()
    draw = ImageDraw.Draw(image)
    decoy_list = [paint_decoy(draw, rng, *spot(), gsd) for _ in range(how_many(rng, decoys))]
    person_list = [paint_person(image, rng, *spot(), gsd) for _ in range(how_many(rng, persons))]
    return Scene(
        name=f"{background.name}-{seed}",
        image=np.asarray(image),
        gsd=gsd,
        persons=person_list,
        decoys=decoy_list,
        valid=background.valid,
    )


def place_people_at(
    background: Scene, people: list[tuple], decoys: int, seed: int, margin_m: float = 5.0, light: Light = CLEAR_DAY
) -> Scene:
    """Put people at chosen spots, as (x, y, pose, colour worn) and perhaps their height and how deep in water they
    stand, in metres, and decoys at random ones, away from the people."""
    rng = np.random.default_rng(seed)
    gsd = background.gsd
    open_cells, cell_m = open_ground(background, margin_m)
    ys, xs = np.nonzero(open_cells)
    free = [(float((x + 0.5) * cell_m), float((y + 0.5) * cell_m)) for x, y in zip(xs[::7], ys[::7])]
    free = [spot for spot in free if all(math.dist(spot, p[:2]) > 8 for p in people)]
    if len(free) < decoys:
        raise ValueError(f"{background.name}: not enough open ground for {decoys} decoys")
    image = background.image.copy()

    def decoy(x: float, y: float) -> Placed:
        """Only the few metres around it are touched: a whole map can be too big to copy or repaint."""
        top, left = max(0, round((y - 3) / gsd)), max(0, round((x - 3) / gsd))
        window = slice(top, round((y + 3) / gsd)), slice(left, round((x + 3) / gsd))
        patch = Image.fromarray(image[window])
        there = paint_decoy(ImageDraw.Draw(patch), rng, x - left * gsd, y - top * gsd, gsd)
        image[window] = np.asarray(patch)
        return replace(there, x=x, y=y)

    decoy_list = [decoy(*free[i]) for i in rng.choice(len(free), decoys, replace=False)]
    person_list = [paint_person(image, rng, x, y, gsd, *how, light=light) for x, y, *how in people]
    return Scene(
        name=f"{background.name}-{seed}",
        image=image,
        gsd=gsd,
        persons=person_list,
        decoys=decoy_list,
        valid=background.valid,
    )


def open_ground(scene: Scene, margin_m: float, cell_m: float = 1.0) -> tuple[np.ndarray, float]:
    """Boolean grid of 1 m cells where a person could plausibly be lying in
    the open, and the cell size."""
    k = max(1, round(cell_m / scene.gsd))
    cell_m = k * scene.gsd
    if isinstance(scene.image, TiledGround):
        columns = scene.image.shape[1] // k
        small, valid = Image.fromarray(scene.image.small(columns)), scene.image.valid(columns)
        w, h = small.size
    else:
        h, w = scene.image.shape[0] // k, scene.image.shape[1] // k
        small = Image.fromarray(scene.image[: h * k, : w * k]).reduce(k)
        valid = (
            np.ones((h, w), bool)
            if scene.valid is None
            else np.asarray(Image.fromarray(scene.valid[: h * k, : w * k].astype(np.uint8) * 255).reduce(k)) == 255
        )
    lum = np.asarray(small.convert("L"), np.float32)
    dark = lum < np.percentile(lum[valid], 30) if valid.any() else np.zeros_like(valid)
    ok = valid & ~dark
    # keep only cells whose neighbours are open too, so nobody is half in a tree
    padded = np.pad(ok, 1, constant_values=False)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ok = ok & padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    m = math.ceil(margin_m / cell_m)
    if m > 0:
        ok[:m], ok[-m:], ok[:, :m], ok[:, -m:] = False, False, False, False
        # and away from the edge of the mapped footprint
        edge = np.pad(valid, m, constant_values=False)
        for dy in (-m, 0, m):
            for dx in (-m, 0, m):
                ok &= edge[m + dy : m + dy + h, m + dx : m + dx + w]
    return ok, cell_m
