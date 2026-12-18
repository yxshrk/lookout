"""Ground scenes for the simulated drone to fly over.

A Scene is one large top-down image of the ground, its scale in metres per
pixel (the ground sampling distance, "GSD"), and where the missing people
really are. World coordinates are metres from the image's top-left corner,
x to the right and y down, so a world point (x, y) is pixel (x / gsd, y / gsd).

Scenes come from three places:
- generate_scene() paints a synthetic wilderness area with trails, rocks,
  trees, person-sized decoys and people in different poses. It needs no
  downloads and every scene is reproducible from its seed.
- load_orthophoto() loads real map imagery (a drone orthomosaic, such as
  those on OpenAerialMap) and place_people() paints people and decoys onto
  that real ground, so the answers are still known.
- load_voc_scene() and mosaic() load real labelled aerial photos (Pascal VOC
  XML boxes, the format HERIDAL uses) and stitch several into one larger area.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from defusedxml import ElementTree as ET
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Target:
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
    image: np.ndarray  # (H, W, 3) uint8
    gsd: float  # metres per pixel
    persons: list[Target]
    decoys: list[Target] = field(default_factory=list)
    trails: list[list[tuple[float, float]]] = field(default_factory=list)  # polylines, metres
    valid: np.ndarray | None = None  # (H, W) bool: where the image has real ground; None means everywhere

    @property
    def width_m(self) -> float:
        return self.image.shape[1] * self.gsd

    @property
    def height_m(self) -> float:
        return self.image.shape[0] * self.gsd


# ---------------------------------------------------------------- synthetic

# Top-down footprint (length, width) in metres for each pose.
POSES = {"lying": (1.7, 0.5), "sitting": (0.9, 0.7), "standing": (0.6, 0.5)}
# Clothing colours from easy to spot to hard. Decoys (tarps, bags, litter)
# reuse them so a colour alone never gives a person away.
COLOURS = [
    (200, 35, 35), (235, 120, 25), (240, 215, 45), (35, 70, 170),
    (225, 225, 220), (25, 25, 30), (85, 95, 55), (90, 70, 50),
]
SKIN = [(225, 190, 160), (190, 140, 100), (120, 85, 60)]
SHADOW = (38, 48, 30)


def generate_scene(
    seed: int,
    width_m: float = 400.0,
    height_m: float = 300.0,
    gsd: float = 0.05,
    persons: tuple[int, int] = (1, 4),
    decoys: tuple[int, int] = (6, 14),
) -> Scene:
    """Paint a reproducible synthetic search area.

    `persons` and `decoys` are inclusive (min, max) counts. About half the
    people are placed near a trail, as lost hikers often are; some end up
    partly under tree canopy.
    """
    rng = np.random.default_rng(seed)
    w_px, h_px = round(width_m / gsd), round(height_m / gsd)
    image = _terrain(rng, w_px, h_px)
    draw = ImageDraw.Draw(image)

    trails = [_trail(draw, rng, width_m, height_m, gsd) for _ in range(_count(rng, (1, 2)))]

    for _ in range(int(width_m * height_m / 1000)):  # rocks
        grey = int(rng.integers(105, 175))
        r = rng.uniform(0.25, 1.2)
        _ellipse(draw, rng.uniform(0, width_m), rng.uniform(0, height_m),
                 r * rng.uniform(1.0, 1.7), r, rng.uniform(0, math.pi), (grey, grey, grey - 6), gsd)

    decoy_list = [_decoy(draw, rng, rng.uniform(2, width_m - 2), rng.uniform(2, height_m - 2), gsd)
                  for _ in range(_count(rng, decoys))]

    trees = _plant_trees(rng, width_m, height_m)

    margin = 5.0
    person_list = []
    for _ in range(_count(rng, persons)):
        if trails and rng.random() < 0.5:
            trail = trails[int(rng.integers(len(trails)))]
            tx, ty = trail[int(rng.integers(len(trail)))]
            x, y = tx + rng.normal(0, 8), ty + rng.normal(0, 8)
        else:
            x, y = rng.uniform(0, width_m), rng.uniform(0, height_m)
        x = float(np.clip(x, margin, width_m - margin))
        y = float(np.clip(y, margin, height_m - margin))

        occluded = False
        for tree in [t for t in trees if _under_tree(t, x, y)]:
            if rng.random() < 0.7:
                trees.remove(tree)  # keep most people visible
            else:
                occluded = True
        person = _person(draw, rng, x, y, gsd)
        person_list.append(replace(person, occluded=occluded))

    for x, y, r in trees:  # drawn last so canopy covers what is under it
        _ellipse(draw, x + TREE_SHADOW[0] * r, y + TREE_SHADOW[1] * r, 2 * r, 2 * r, 0, SHADOW, gsd)
        _ellipse(draw, x, y, 2 * r, 2 * r, 0, (40, 72, 38), gsd)
        _ellipse(draw, x - 0.25 * r, y - 0.25 * r, r, r, 0, (58, 95, 50), gsd)

    return Scene(
        name=f"synthetic-{seed}",
        image=np.asarray(image),
        gsd=gsd,
        persons=person_list,
        decoys=decoy_list,
        trails=trails,
    )


def _count(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    return int(rng.integers(bounds[0], bounds[1] + 1))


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


def _trail(draw: ImageDraw.ImageDraw, rng: np.random.Generator,
           width_m: float, height_m: float, gsd: float) -> list[tuple[float, float]]:
    """A dirt trail entering on the left edge and wandering across."""
    x, y = 0.0, rng.uniform(0.2, 0.8) * height_m
    heading = rng.normal(0, 0.3)
    points = [(x, y)]
    while 0 <= x <= width_m and 0 <= y <= height_m and len(points) < 1000:
        heading = float(np.clip(heading + rng.normal(0, 0.25), -1.2, 1.2))
        x, y = x + 5 * math.cos(heading), y + 5 * math.sin(heading)
        points.append((x, y))
    draw.line([(px / gsd, py / gsd) for px, py in points], fill=(150, 132, 102),
              width=max(1, round(1.6 / gsd)), joint="curve")
    return [(float(px), float(py)) for px, py in points]


TREE_SHADOW = (0.4, 0.35)  # shadow offset as a fraction of canopy radius


def _under_tree(tree: tuple[float, float, float], x: float, y: float, body: float = 0.8) -> bool:
    """Whether a tree's canopy or shadow covers a person standing at (x, y)."""
    tx, ty, r = tree
    return (math.hypot(tx - x, ty - y) < r + body
            or math.hypot(tx + TREE_SHADOW[0] * r - x, ty + TREE_SHADOW[1] * r - y) < r + body)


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


def _ellipse(draw: ImageDraw.ImageDraw, x: float, y: float, length: float, width: float,
             angle: float, colour: tuple[int, int, int], gsd: float, sides: int = 24) -> tuple[float, float]:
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


def _person(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x: float, y: float, gsd: float) -> Target:
    pose = list(POSES)[int(rng.integers(len(POSES)))]
    length, width = POSES[pose]
    angle = rng.uniform(0, 2 * math.pi)
    _ellipse(draw, x + 0.35, y + 0.3, length * 1.05, width * 1.1, angle, SHADOW, gsd)
    w, h = _ellipse(draw, x, y, length, width, angle, COLOURS[int(rng.integers(len(COLOURS)))], gsd)
    head = 0.22
    offset = 0.0 if pose == "standing" else length / 2 - head / 2
    skin = SKIN[int(rng.integers(len(SKIN)))]
    _ellipse(draw, x + offset * math.cos(angle), y + offset * math.sin(angle), head, head, 0, skin, gsd)
    return Target(x, y, w, h)


def _decoy(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x: float, y: float, gsd: float) -> Target:
    """A tarp, bag or piece of litter: person-sized and person-coloured."""
    length, width = rng.uniform(0.5, 1.8), rng.uniform(0.4, 1.0)
    colour = COLOURS[int(rng.integers(len(COLOURS)))]
    w, h = _ellipse(draw, x, y, length, width, rng.uniform(0, math.pi), colour, gsd, sides=4)
    return Target(x, y, w, h)


# -------------------------------------------------------- real map imagery

def load_orthophoto(path: str | Path, gsd: float, target_gsd: float = 0.05,
                    name: str | None = None) -> Scene:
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


def place_people(background: Scene, seed: int, persons: tuple[int, int] = (1, 4),
                 decoys: tuple[int, int] = (6, 14), margin_m: float = 5.0) -> Scene:
    """Paint missing people and person-sized decoys onto real ground.

    People only go on open ground: inside the mapped area, away from its
    edges, and not on the darkest patches (tree canopy and deep shadow),
    since a person painted there would sit on top of the tree rather than
    under it. So unlike synthetic scenes, nobody here is occluded.
    """
    rng = np.random.default_rng(seed)
    gsd = background.gsd
    open_cells, cell_m = _open_ground(background, margin_m)
    if not open_cells.any():
        raise ValueError(f"{background.name}: no open ground to place people on")
    ys, xs = np.nonzero(open_cells)

    def spot() -> tuple[float, float]:
        i = int(rng.integers(len(xs)))
        return float((xs[i] + rng.random()) * cell_m), float((ys[i] + rng.random()) * cell_m)

    image = Image.fromarray(background.image).copy()
    draw = ImageDraw.Draw(image)
    decoy_list = [_decoy(draw, rng, *spot(), gsd) for _ in range(_count(rng, decoys))]
    person_list = [_person(draw, rng, *spot(), gsd) for _ in range(_count(rng, persons))]
    return Scene(name=f"{background.name}-{seed}", image=np.asarray(image), gsd=gsd,
                 persons=person_list, decoys=decoy_list, valid=background.valid)


def _open_ground(scene: Scene, margin_m: float, cell_m: float = 1.0) -> tuple[np.ndarray, float]:
    """Boolean grid of 1 m cells where a person could plausibly be lying in
    the open, and the cell size."""
    k = max(1, round(cell_m / scene.gsd))
    cell_m = k * scene.gsd
    h, w = scene.image.shape[0] // k, scene.image.shape[1] // k
    small = Image.fromarray(scene.image[:h * k, :w * k]).reduce(k)
    lum = np.asarray(small.convert("L"), np.float32)
    valid = (np.ones((h, w), bool) if scene.valid is None
             else np.asarray(Image.fromarray(scene.valid[:h * k, :w * k].astype(np.uint8) * 255).reduce(k)) == 255)
    dark = lum < np.percentile(lum[valid], 30) if valid.any() else np.zeros_like(valid)
    ok = valid & ~dark
    # keep only cells whose neighbours are open too, so nobody is half in a tree
    padded = np.pad(ok, 1, constant_values=False)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ok = ok & padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    m = math.ceil(margin_m / cell_m)
    if m > 0:
        ok[:m], ok[-m:], ok[:, :m], ok[:, -m:] = False, False, False, False
        # and away from the edge of the mapped footprint
        edge = np.pad(valid, m, constant_values=False)
        for dy in (-m, 0, m):
            for dx in (-m, 0, m):
                ok &= edge[m + dy:m + dy + h, m + dx:m + dx + w]
    return ok, cell_m


# ------------------------------------------------ real labelled aerial photos

def load_voc_scene(image_path: str | Path, annotation_path: str | Path, gsd: float,
                   name: str | None = None) -> Scene:
    """Load one labelled aerial photo. Every box in the Pascal VOC XML file is
    taken as a person. `gsd` is the photo's metres per pixel, which the
    datasets do not record per image, so it has to be estimated from the
    flight altitude and camera."""
    image = np.asarray(Image.open(image_path).convert("RGB"))
    persons = []
    for obj in ET.parse(annotation_path).getroot().iter("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        x0, y0, x1, y1 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        persons.append(Target((x0 + x1) / 2 * gsd, (y0 + y1) / 2 * gsd, (x1 - x0) * gsd, (y1 - y0) * gsd))
    return Scene(name=name or Path(image_path).stem, image=image, gsd=gsd, persons=persons)


def mosaic(scenes: list[Scene], cols: int, name: str = "mosaic") -> Scene:
    """Tile scenes into one larger search area, row by row. All scenes must
    share a GSD; smaller tiles are padded with black (outside the map)."""
    if not scenes:
        raise ValueError("mosaic needs at least one scene")
    gsd = scenes[0].gsd
    if any(not math.isclose(s.gsd, gsd) for s in scenes):
        raise ValueError("all scenes in a mosaic must share the same gsd")
    cell_h = max(s.image.shape[0] for s in scenes)
    cell_w = max(s.image.shape[1] for s in scenes)
    rows = math.ceil(len(scenes) / cols)
    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), np.uint8)
    persons, decoys = [], []
    for i, s in enumerate(scenes):
        oy, ox = (i // cols) * cell_h, (i % cols) * cell_w
        canvas[oy:oy + s.image.shape[0], ox:ox + s.image.shape[1]] = s.image
        shift = lambda t: replace(t, x=t.x + ox * gsd, y=t.y + oy * gsd)  # noqa: E731
        persons += [shift(p) for p in s.persons]
        decoys += [shift(d) for d in s.decoys]
    return Scene(name=name, image=canvas, gsd=gsd, persons=persons, decoys=decoys)
