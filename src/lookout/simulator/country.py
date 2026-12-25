"""A painted piece of country to fly over, with trails, rocks, trees, people and decoys. It needs no downloads, and
every one can be made again from its seed. Tests and plain sweeps use it; the missions fly over real maps."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from .people import how_many, paint_decoy, paint_ellipse, paint_person
from .scene import Scene

SHADOW = (38, 48, 30)
TREE_SHADOW = (0.4, 0.35)  # shadow offset as a fraction of canopy radius
EDGE_M = 5.0  # nobody is closer to the edge than this


def generate_scene(
    seed: int,
    width_m: float = 400.0,
    height_m: float = 300.0,
    gsd: float = 0.05,
    persons: tuple[int, int] = (1, 4),
    decoys: tuple[int, int] = (6, 14),
) -> Scene:
    """`persons` and `decoys` are the smallest and the largest number of them. About half the people are near a trail,
    as lost hikers often are, and some end up partly under trees."""
    rng = np.random.default_rng(seed)
    image = _terrain(rng, round(width_m / gsd), round(height_m / gsd))
    draw = ImageDraw.Draw(image)
    trails = [_trail(draw, rng, width_m, height_m, gsd) for _ in range(how_many(rng, (1, 2)))]
    _paint_rocks(draw, rng, width_m, height_m, gsd)
    litter = [
        paint_decoy(draw, rng, rng.uniform(2, width_m - 2), rng.uniform(2, height_m - 2), gsd)
        for _ in range(how_many(rng, decoys))
    ]
    trees = _plant_trees(rng, width_m, height_m)
    people = []
    for _ in range(how_many(rng, persons)):
        x, y = _somewhere(rng, trails, width_m, height_m)
        hidden = _fell_trees(rng, trees, x, y)
        people.append(replace(paint_person(image, rng, x, y, gsd), occluded=hidden))
    _paint_trees(draw, trees, gsd)  # last, so that they cover what is under them
    return Scene(f"synthetic-{seed}", np.asarray(image), gsd, people, litter, trails)


def _noise(rng: np.random.Generator, w: int, h: int, octaves: int = 5) -> np.ndarray:
    """Smooth value noise in [0, 1], shape (h, w)."""
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for octave in range(octaves):
        cells_x = 3 * 2**octave
        cells_y = max(2, round(cells_x * h / w))
        grid = rng.random((cells_y, cells_x), dtype=np.float32)
        layer = Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC)
        out += amp * np.asarray(layer)
        amp *= 0.5
    return (out - out.min()) / max(float(out.max() - out.min()), 1e-6)


def _terrain(rng: np.random.Generator, w_px: int, h_px: int) -> Image.Image:
    """Grass that shifts between dry and lush, with patches of bare soil."""
    lw, lh = max(w_px // 4, 8), max(h_px // 4, 8)
    moist = _noise(rng, lw, lh)[..., None]
    soil = _noise(rng, lw, lh)[..., None]
    dry, lush, dirt = np.array([150, 145, 95]), np.array([78, 112, 52]), np.array([128, 108, 84])
    rgb = dry + (lush - dry) * moist
    rgb = rgb + (dirt - rgb) * np.clip((soil - 0.65) * 3, 0, 1)
    base = Image.fromarray(rgb.astype(np.uint8)).resize((w_px, h_px), Image.Resampling.BILINEAR)
    arr = np.asarray(base, np.int16) + rng.integers(-10, 11, (h_px, w_px, 1), dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _trail(
    draw: ImageDraw.ImageDraw, rng: np.random.Generator, width_m: float, height_m: float, gsd: float
) -> list[tuple[float, float]]:
    """A dirt trail entering on the left edge and wandering across."""
    x, y = 0.0, rng.uniform(0.2, 0.8) * height_m
    heading = rng.normal(0, 0.3)
    points = [(x, y)]
    while 0 <= x <= width_m and 0 <= y <= height_m and len(points) < 1000:
        heading = float(np.clip(heading + rng.normal(0, 0.25), -1.2, 1.2))
        x, y = x + 5 * math.cos(heading), y + 5 * math.sin(heading)
        points.append((x, y))
    draw.line(
        [(px / gsd, py / gsd) for px, py in points], fill=(150, 132, 102), width=max(1, round(1.6 / gsd)), joint="curve"
    )
    return [(float(px), float(py)) for px, py in points]


def _paint_rocks(
    draw: ImageDraw.ImageDraw, rng: np.random.Generator, width_m: float, height_m: float, gsd: float
) -> None:
    for _ in range(int(width_m * height_m / 1000)):
        grey = int(rng.integers(105, 175))
        r = rng.uniform(0.25, 1.2)
        x, y = rng.uniform(0, width_m), rng.uniform(0, height_m)
        long, angle = r * rng.uniform(1.0, 1.7), rng.uniform(0, math.pi)
        paint_ellipse(draw, x, y, long, r, angle, (grey, grey, grey - 6), gsd)


def _plant_trees(rng: np.random.Generator, width_m: float, height_m: float) -> list[tuple[float, float, float]]:
    """Trees as (x, y, radius) in metres, clustered into patches of forest."""
    forest = _noise(rng, 64, max(2, round(64 * height_m / width_m)))
    fh, fw = forest.shape
    trees = []
    for _ in range(int(width_m * height_m / 40)):
        x, y = rng.uniform(0, width_m), rng.uniform(0, height_m)
        density = forest[min(int(y / height_m * fh), fh - 1), min(int(x / width_m * fw), fw - 1)]
        if rng.random() < (density - 0.55) * 4:
            trees.append((float(x), float(y), float(rng.uniform(1.5, 4.5))))
    return trees


def _somewhere(rng: np.random.Generator, trails: list, width_m: float, height_m: float) -> tuple[float, float]:
    """Where somebody is lost: as often as not within a few metres of a trail."""
    if trails and rng.random() < 0.5:
        trail = trails[int(rng.integers(len(trails)))]
        x, y = trail[int(rng.integers(len(trail)))]
        x, y = x + rng.normal(0, 8), y + rng.normal(0, 8)
    else:
        x, y = rng.uniform(0, width_m), rng.uniform(0, height_m)
    return float(np.clip(x, EDGE_M, width_m - EDGE_M)), float(np.clip(y, EDGE_M, height_m - EDGE_M))


def _fell_trees(rng: np.random.Generator, trees: list[tuple[float, float, float]], x: float, y: float) -> bool:
    """Take away most of the trees over a person, so that most people can be seen. Returns whether any is left."""
    hidden = False
    for tree in [t for t in trees if _under_tree(t, x, y)]:
        if rng.random() < 0.7:
            trees.remove(tree)
        else:
            hidden = True
    return hidden


def _under_tree(tree: tuple[float, float, float], x: float, y: float, body: float = 0.8) -> bool:
    """Whether a tree's canopy or shadow covers a person standing at (x, y)."""
    tx, ty, r = tree
    return (
        math.hypot(tx - x, ty - y) < r + body
        or math.hypot(tx + TREE_SHADOW[0] * r - x, ty + TREE_SHADOW[1] * r - y) < r + body
    )


def _paint_trees(draw: ImageDraw.ImageDraw, trees: list[tuple[float, float, float]], gsd: float) -> None:
    for x, y, r in trees:
        paint_ellipse(draw, x + TREE_SHADOW[0] * r, y + TREE_SHADOW[1] * r, 2 * r, 2 * r, 0, SHADOW, gsd)
        paint_ellipse(draw, x, y, 2 * r, 2 * r, 0, (40, 72, 38), gsd)
        paint_ellipse(draw, x - 0.25 * r, y - 0.25 * r, r, r, 0, (58, 95, 50), gsd)
